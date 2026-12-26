//! GGUF block formats candle has no type for: they are decoded while loading
//! and kept in a format it can compute with.
//!
//! The layouts are ggml's; the checksums in the tests come from its Python
//! package.

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};
use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::{Device, Tensor};
use half::f16;

use super::gguf_grids as grids;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockFormat {
    Iq1S,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Nl,
    Iq4Xs,
    /// `{-1, 0, 1}`, five to a byte.
    Ternary5 { block: usize },
    /// `{-1, 0, 1}` in two bits, 256 to a block.
    Ternary2,
    Q1,
    Q2,
    MxFp4,
    NvFp4,
    Fp8,
}
use BlockFormat::*;

/// Sixteen levels, denser near zero.
const IQ4_LEVELS: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
/// 4-bit floats, doubled.
const FP4_LEVELS: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.];

/// `entries * N` values from the digits in `hex`, each `bits` wide.
fn unpack<const N: usize>(hex: &str, bits: u32, digit: &[f32]) -> Vec<[f32; N]> {
    let nibble = |b: u8| (b as char).to_digit(16).unwrap_or(0);
    let (per_byte, mask) = (8 / bits, (1u32 << bits) - 1);
    let values: Vec<f32> = hex
        .as_bytes()
        .chunks_exact(2)
        .map(|h| nibble(h[0]) << 4 | nibble(h[1]))
        .flat_map(|byte| (0..per_byte).map(move |i| byte >> (i * bits) & mask))
        .map(|d| digit.get(d as usize).copied().unwrap_or(0.0))
        .collect();
    values.chunks_exact(N).map(|c| std::array::from_fn(|i| c[i])).collect()
}

struct Tables {
    iq1: Vec<[f32; 8]>,
    iq2_xxs: Vec<[f32; 8]>,
    iq2_xs: Vec<[f32; 8]>,
    iq2_s: Vec<[f32; 8]>,
    iq3_xxs: Vec<[f32; 4]>,
    iq3_s: Vec<[f32; 4]>,
    signs: Vec<u8>,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let two = [8., 25., 43.];
        Tables {
            iq1: unpack(grids::IQ1, 2, &[-1., 0., 1.]),
            iq2_xxs: unpack(grids::IQ2_XXS, 2, &two),
            iq2_xs: unpack(grids::IQ2_XS, 2, &two),
            iq2_s: unpack(grids::IQ2_S, 2, &two),
            // Three bits to a digit do not fill a byte: they are stored in four.
            iq3_xxs: unpack(grids::IQ3_XXS, 4, &[4., 12., 20., 28., 36., 44., 52., 62.]),
            iq3_s: unpack(grids::IQ3_S, 4, &[1., 3., 5., 7., 9., 11., 13., 15.]),
            signs: (0..128u8).map(|i| i | ((i.count_ones() as u8 & 1) << 7)).collect(),
        }
    })
}

fn word(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}

fn long(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

fn half_at(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

fn nibble(b: &[u8], i: usize) -> u8 {
    b[i / 2] >> (4 * (i % 2)) & 15
}

/// `scale * entry`, negated where `signs` has a bit.
fn put(out: &mut [f32], scale: f32, entry: &[f32], signs: u8) {
    for (i, (o, &g)) in out.iter_mut().zip(entry).enumerate() {
        *o = scale * if signs >> i & 1 == 1 { -g } else { g };
    }
}

impl BlockFormat {
    /// The format of a ggml type number, `None` if it is not one of these.
    pub fn of(ggml_type: u32) -> Option<Self> {
        Some(match ggml_type {
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            29 => Iq1M,
            34 => Ternary5 { block: 256 },
            35 => Ternary2,
            39 => MxFp4,
            40 => NvFp4,
            41 => Q1,
            42 => Q2,
            43 => Fp8,
            143 => Ternary5 { block: 128 },
            _ => return None,
        })
    }

    /// Values in a block and the bytes it takes.
    pub fn block(self) -> (usize, usize) {
        match self {
            Iq1S => (256, 50),
            Iq1M => (256, 56),
            Iq2Xxs => (256, 66),
            Iq2Xs => (256, 74),
            Iq2S => (256, 82),
            Iq3Xxs => (256, 98),
            Iq3S => (256, 110),
            Iq4Xs => (256, 136),
            Iq4Nl => (32, 18),
            Ternary5 { block } => (block, block / 64 * 13 + 2),
            Ternary2 => (256, 66),
            MxFp4 => (32, 17),
            NvFp4 => (64, 36),
            Q1 => (128, 18),
            Q2 => (64, 18),
            Fp8 => (1, 1),
        }
    }

    /// The type rows of `cols` values are kept in. It has more levels than the
    /// stored one, so that the second rounding stays far below the first.
    pub fn kept_as(self, cols: usize) -> GgmlDType {
        match self {
            Fp8 => GgmlDType::F16,
            _ if cols % 256 != 0 => GgmlDType::Q8_0,
            Iq4Nl | Iq4Xs | MxFp4 | NvFp4 => GgmlDType::Q6K,
            _ => GgmlDType::Q5K,
        }
    }

    /// Decodes whole blocks.
    pub fn decode(self, bytes: &[u8], out: &mut [f32]) -> Result<()> {
        let (values, size) = self.block();
        if bytes.len() % size != 0 || bytes.len() / size * values != out.len() {
            bail!("{} bytes of {self:?} do not hold {} values", bytes.len(), out.len());
        }
        let t = tables();
        for (b, out) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(values)) {
            self.decode_block(t, b, out);
        }
        Ok(())
    }

    /// `b` and `out` have the lengths `block` gives.
    fn decode_block(self, t: &Tables, b: &[u8], out: &mut [f32]) {
        match self {
            Iq2Xxs => {
                let d = half_at(b, 0);
                for (i, out) in out.chunks_exact_mut(32).enumerate() {
                    let (ids, s) = (&b[2 + 8 * i..], long(&b[2..], 2 * i + 1));
                    let scale = d * (0.5 + (s >> 28) as f32) * 0.25;
                    for (j, out) in out.chunks_exact_mut(8).enumerate() {
                        put(out, scale, &t.iq2_xxs[ids[j] as usize], t.signs[(s >> (7 * j) & 127) as usize]);
                    }
                }
            }
            Iq2Xs => {
                let d = half_at(b, 0);
                for (i, out) in out.chunks_exact_mut(8).enumerate() {
                    let q = word(&b[2..], i) as usize;
                    let scale = d * (0.5 + nibble(&b[66..], i / 2) as f32) * 0.25;
                    put(out, scale, &t.iq2_xs[q & 511], t.signs[q >> 9]);
                }
            }
            Iq2S => {
                let d = half_at(b, 0);
                for (i, out) in out.chunks_exact_mut(8).enumerate() {
                    let q = b[2 + i] as usize | (b[66 + i / 4] as usize >> (2 * (i % 4)) & 3) << 8;
                    let scale = d * (0.5 + nibble(&b[74..], i / 2) as f32) * 0.25;
                    put(out, scale, &t.iq2_s[q], b[34 + i]);
                }
            }
            Iq3Xxs => {
                let d = half_at(b, 0);
                for (i, out) in out.chunks_exact_mut(8).enumerate() {
                    let s = long(&b[66..], i / 4);
                    let scale = d * (0.5 + (s >> 28) as f32) * 0.5;
                    let signs = t.signs[(s >> (7 * (i % 4)) & 127) as usize];
                    let (lo, hi) = out.split_at_mut(4);
                    put(lo, scale, &t.iq3_xxs[b[2 + 2 * i] as usize], signs);
                    put(hi, scale, &t.iq3_xxs[b[3 + 2 * i] as usize], signs >> 4);
                }
            }
            Iq3S => {
                let d = half_at(b, 0);
                for (i, out) in out.chunks_exact_mut(4).enumerate() {
                    let q = b[2 + i] as usize | (b[66 + i / 8] as usize >> (i % 8) & 1) << 8;
                    let scale = d * (1 + 2 * nibble(&b[106..], i / 8)) as f32;
                    put(out, scale, &t.iq3_s[q], b[74 + i / 2] >> (4 * (i % 2)));
                }
            }
            Iq1S => {
                let d = half_at(b, 0);
                for (i, out) in out.chunks_exact_mut(8).enumerate() {
                    let h = word(&b[34..], i / 4) as usize;
                    let scale = d * (2 * (h >> 12 & 7) + 1) as f32;
                    let shift = if h & 0x8000 == 0 { 0.125 } else { -0.125 };
                    let entry = t.iq1[b[2 + i] as usize | (h >> (3 * (i % 4)) & 7) << 8].map(|g| g + shift);
                    put(out, scale, &entry, 0);
                }
            }
            Iq1M => {
                let scales = &b[48..];
                // The block's scale is spread over the tops of four words.
                let d = (0..4).fold(0u16, |d, i| d | (word(scales, i) & 0xF000) >> (12 - 4 * i));
                let d = f16::from_bits(d).to_f32();
                for (i, out) in out.chunks_exact_mut(8).enumerate() {
                    let h = nibble(&b[32..], i) as usize;
                    let scale = d * (2 * (word(scales, i / 8) >> (3 * (i / 2 % 4)) & 7) + 1) as f32;
                    let shift = if h & 8 == 0 { 0.125 } else { -0.125 };
                    let entry = t.iq1[b[i] as usize | (h & 7) << 8].map(|g| g + shift);
                    put(out, scale, &entry, 0);
                }
            }
            Iq4Nl => levels(half_at(b, 0), &IQ4_LEVELS, &b[2..], out),
            Iq4Xs => {
                let (d, high) = (half_at(b, 0), word(b, 1));
                for (i, out) in out.chunks_exact_mut(32).enumerate() {
                    let scale = (nibble(&b[4..], i) as u16 | (high >> (2 * i) & 3) << 4) as f32 - 32.0;
                    levels(d * scale, &IQ4_LEVELS, &b[8 + 16 * i..], out);
                }
            }
            MxFp4 => {
                let e = b[0] as u32;
                let d = f32::from_bits(if e < 2 { 0x0020_0000 << e } else { (e - 1) << 23 });
                levels(d, &FP4_LEVELS, &b[1..], out)
            }
            NvFp4 => {
                for (i, out) in out.chunks_exact_mut(16).enumerate() {
                    let d = if b[i] == 0x7F { 0.0 } else { fp8(b[i]) * 0.5 };
                    levels(d, &FP4_LEVELS, &b[4 + 8 * i..], out);
                }
            }
            Ternary5 { block } => {
                // Lanes of 32 (or 16), then 16 (or 8), then 4 (or 2) bytes; the
                // last hold four digits to a byte, the others five.
                let d = half_at(b, out.len() / 64 * 13);
                let lanes = [block / 8, block / 16, block / 64];
                let (mut at, mut o) = (0, 0);
                for (lane, digits) in lanes.into_iter().zip([5u32, 5, 4]) {
                    for n in 0..digits {
                        for &q in &b[at..at + lane] {
                            let digit = q.wrapping_mul(3u8.pow(n)) as u16 * 3 >> 8;
                            out[o] = d * (digit as f32 - 1.0);
                            o += 1;
                        }
                    }
                    at += lane;
                }
            }
            Ternary2 => {
                let d = half_at(b, 64);
                for (i, o) in out.iter_mut().enumerate() {
                    *o = d * ((b[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3) as f32 - 1.0);
                }
            }
            Q1 => {
                let d = half_at(b, 0);
                for (i, o) in out.iter_mut().enumerate() {
                    *o = if b[2 + i / 8] >> (i % 8) & 1 == 1 { d } else { -d };
                }
            }
            Q2 => {
                let d = half_at(b, 0);
                for (i, o) in out.iter_mut().enumerate() {
                    *o = d * ((b[2 + i / 4] >> (2 * (i % 4)) & 3) as f32 - 1.0);
                }
            }
            Fp8 => {
                let v = if b[0] & 0x7F == 0x7F { f32::NAN } else { fp8(b[0]) };
                out[0] = if b[0] & 0x80 == 0 { v } else { -v };
            }
        }
    }

    /// A stored tensor in the type it is kept in, on `dev`.
    pub fn convert(self, dims: &[usize], bytes: &[u8], dev: &Device) -> Result<QTensor> {
        let cols = dims.last().copied().filter(|&c| c > 0).ok_or_else(|| anyhow!("a tensor without a size"))?;
        let rows = dims.iter().product::<usize>() / cols;
        let kept = self.quantize(rows, cols, bytes, self.kept_as(cols))?;
        if dev.is_cpu() && dims.len() == 2 {
            return Ok(kept);
        }
        Ok(QTensor::new(QStorage::from_data(kept.data()?, dev, kept.dtype())?, dims)?)
    }

    /// `rows` rows of `cols` values as `[rows, cols]` of `dt` on the host.
    pub fn quantize(self, rows: usize, cols: usize, bytes: &[u8], dt: GgmlDType) -> Result<QTensor> {
        let len = self.row_bytes(cols)?;
        llm_kernel::linear::quantize_rows(rows, cols, dt, |start, n| {
            self.rows(bytes.get(start * len..(start + n) * len).ok_or_else(|| anyhow!("rows {start}+{n} of {rows}"))?, n, cols)
        })
    }

    /// `n` stored rows as `[n, cols]` F32.
    pub fn rows(self, bytes: &[u8], n: usize, cols: usize) -> Result<Tensor> {
        let mut out = vec![0f32; n * cols];
        self.decode(bytes, &mut out)?;
        Ok(Tensor::from_vec(out, (n, cols), &Device::Cpu)?)
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let (values, size) = self.block();
        if cols % values != 0 {
            bail!("rows of {cols} values are not whole blocks of {values}");
        }
        Ok(cols / values * size)
    }
}

/// Blocks of 4-bit codes: the low halves of all bytes, then the high ones.
fn levels(scale: f32, levels: &[f32; 16], codes: &[u8], out: &mut [f32]) {
    let half = out.len() / 2;
    let (lo, hi) = out.split_at_mut(half);
    for ((&c, lo), hi) in codes.iter().zip(lo).zip(hi) {
        *lo = scale * levels[(c & 15) as usize];
        *hi = scale * levels[(c >> 4) as usize];
    }
}

/// The size of an 8-bit float with 4 exponent and 3 fraction bits.
fn fp8(b: u8) -> f32 {
    let (e, m) = (b >> 3 & 15, (b & 7) as f32);
    if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7) }
}

/// Formats by tensor name.
pub type Formats = HashMap<String, BlockFormat>;

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte stream `gguf` decoded for the checksums.
    fn stream(n: usize) -> Vec<u8> {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut out = Vec::with_capacity(n + 8);
        while out.len() < n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.extend(x.to_le_bytes());
        }
        out.truncate(n);
        out
    }

    /// FNV-1a of the values' bits, for 1024 blocks decoded by ggml's own
    /// Python package (gguf-py `quants.py`).
    const EXPECTED: [(u32, usize, usize, u64); 17] = [
        (16, 256, 66, 0xe6d662359790fc4d),
        (17, 256, 74, 0x41e310c06ac5ca41),
        (18, 256, 98, 0x4b1123481ec7bb15),
        (19, 256, 50, 0xf907b2f379eb0645),
        (20, 32, 18, 0xe61a3a090e6dd0a5),
        (21, 256, 110, 0x8f96c8c3cd1269a5),
        (22, 256, 82, 0x057e00651cd006e9),
        (23, 256, 136, 0xdc271808db2c39c9),
        (29, 256, 56, 0xbb6d656d3707a605),
        (34, 256, 54, 0x065fab456b468125),
        (35, 256, 66, 0xd03688e1f9546325),
        (39, 32, 17, 0x0aa3b19991db569f),
        (40, 64, 36, 0x541bdf5a1b4e2325),
        (41, 128, 18, 0xd8bcd1563ff29425),
        (42, 64, 18, 0x6ef3cc1a03549ba5),
        (43, 1, 1, 0x7949edb80a10bd5f),
        (143, 128, 28, 0x1ecb548571811725),
    ];

    #[test]
    fn every_format_decodes_like_ggml() -> Result<()> {
        let mut wrong = Vec::new();
        for (id, block, size, want) in EXPECTED {
            let f = BlockFormat::of(id).ok_or_else(|| anyhow!("type {id}"))?;
            assert_eq!(f.block(), (block, size), "{f:?}");
            let mut out = vec![0f32; 1024 * block];
            f.decode(&stream(1024 * size), &mut out)?;
            let hash = out.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                let bits = if v.is_finite() { (v + 0.0).to_bits() } else { 1 };
                (h ^ bits as u64).wrapping_mul(0x100_0000_01b3)
            });
            if hash != want {
                wrong.push(f);
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
        assert!(BlockFormat::of(12).is_none());
        assert!(Iq4Xs.decode(&[0; 135], &mut [0.0; 256]).is_err());
        assert!(Iq4Xs.row_bytes(128).is_err());
        Ok(())
    }

    /// The second rounding is small against what the format itself lost, which
    /// is a fifth and more of the values' size at two bits.
    #[test]
    fn keeping_a_tensor_in_another_format_changes_it_little() -> Result<()> {
        for (id, block, size, _) in EXPECTED {
            let f = BlockFormat::of(id).ok_or_else(|| anyhow!("type {id}"))?;
            let cols = block.max(256) * 2;
            let mut bytes = stream(cols / block * size * 8);
            // Block scales of one size, as in a real tensor.
            let one = f16::from_f32(0.01).to_le_bytes();
            for b in bytes.chunks_exact_mut(size) {
                match f {
                    Iq1M => (0..4).for_each(|i| {
                        let top = (u16::from_le_bytes(one) << (12 - 4 * i)) & 0xF000;
                        let w = word(&b[48..], i) & 0x0FFF | top;
                        b[48 + 2 * i..50 + 2 * i].copy_from_slice(&w.to_le_bytes());
                    }),
                    Ternary5 { .. } | Ternary2 => b[size - 2..].copy_from_slice(&one),
                    MxFp4 => b[0] = 120,
                    NvFp4 => b[..4].fill(0x20),
                    Fp8 => b[0] &= 0xBF,
                    _ => b[..2].copy_from_slice(&one),
                }
            }
            let want = f.rows(&bytes, 8, cols)?;
            let q = f.convert(&[8, cols], &bytes, &Device::Cpu)?;
            assert_eq!(q.dtype(), f.kept_as(cols));
            let off = (q.dequantize(&Device::Cpu)? - &want)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
            let off = (off / want.sqr()?.sum_all()?.to_scalar::<f32>()?).sqrt();
            println!("{f:?} as {:?}: {:.2}%", q.dtype(), off * 100.0);
            assert!(off < 0.05, "{f:?}: {off}");
        }
        Ok(())
    }
}
