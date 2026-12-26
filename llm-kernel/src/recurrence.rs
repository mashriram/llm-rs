//! `S = decay * S + a b^T`, `out = S c` with a state per sequence, on any
//! device: the recurrence of the state-space layers (Mamba 1 and 2 and their
//! relatives) after their discretization, which is plain math per token.

use anyhow::{ensure, Result};
use candle_core::{DType, Tensor};

use crate::cpu_recurrence::{self, Read, Recurrence};
use crate::ssm_conv::Seqs;

/// `a` `[N, H, R]`, `b` and `c` `[N, H, C]`, `decay` `[N, H]` or `[N, H, C]`,
/// all F32; `pool` holds `[H, R, C]` per slot. Returns `[N, H, R]`.
pub fn linear_recurrence(pool: &Tensor, seqs: Seqs<'_>, a: &Tensor, b: &Tensor, decay: &Tensor, c: &Tensor) -> Result<Tensor> {
    let ((n, h, r), (_, _, k)) = (a.dims3()?, b.dims3()?);
    ensure!(
        b.dims() == [n, h, k] && c.dims() == [n, h, k] && (decay.dims() == [n, h] || decay.dims() == [n, h, k]),
        "recurrence: shapes disagree: a {:?}, b {:?}, decay {:?}, c {:?}", a.dims(), b.dims(), decay.dims(), c.dims()
    );
    if cpu_recurrence::ok(pool) {
        return cpu_recurrence::recurrence(pool, seqs, &Recurrence { a, b, decay, decay_by_row: false, correct: None, read: Read::Cols(c) });
    }
    if decay.rank() == 2 && crate::mamba2::fused_ok(pool.device(), k) {
        let one = Tensor::ones((n, h), DType::F32, pool.device())?;
        let no_skip = Tensor::zeros(h, DType::F32, pool.device())?;
        return match seqs {
            Seqs::Decode { slots } => crate::mamba2::fused_decode(pool, slots, a, b, c, &one, decay, &no_skip),
            Seqs::Packed { slots, cu_seqlens } => {
                let mut out = Vec::with_capacity(slots.len());
                for (i, &slot) in slots.iter().enumerate() {
                    let (at, len) = (cu_seqlens[i] as usize, (cu_seqlens[i + 1] - cu_seqlens[i]) as usize);
                    let of = |t: &Tensor| t.narrow(0, at, len)?.contiguous();
                    out.push(crate::mamba2::fused_prefill(pool, slot, &of(a)?, &of(b)?, &of(c)?, &of(&one)?, &of(decay)?, &no_skip)?);
                }
                Ok(Tensor::cat(&out, 0)?)
            }
        };
    }
    let decay = if decay.rank() == 2 { decay.reshape((n, h, 1, 1))? } else { decay.unsqueeze(2)? };
    let gain = a.unsqueeze(3)?.broadcast_mul(&b.unsqueeze(2)?)?; // [N, H, R, C]
    let c = c.unsqueeze(3)?; // [N, H, C, 1]
    let row = h * r * k;
    match seqs {
        Seqs::Decode { slots } => {
            let state = pool.index_select(slots, 0)?.to_dtype(DType::F32)?.reshape((n, h, r, k))?;
            let state = (state.broadcast_mul(&decay)? + gain)?;
            let at = slots.unsqueeze(1)?.broadcast_as((n, row))?.contiguous()?;
            pool.scatter_set(&at, &state.reshape((n, row))?.to_dtype(pool.dtype())?.contiguous()?, 0)?;
            Ok(state.matmul(&c)?.squeeze(3)?)
        }
        Seqs::Packed { slots, cu_seqlens } => {
            let mut out = Vec::with_capacity(n);
            for (i, &slot) in slots.iter().enumerate() {
                let mut state = pool.narrow(0, slot as usize, 1)?.to_dtype(DType::F32)?.reshape((1, h, r, k))?;
                for t in cu_seqlens[i] as usize..cu_seqlens[i + 1] as usize {
                    state = (state.broadcast_mul(&decay.narrow(0, t, 1)?)? + gain.narrow(0, t, 1)?)?;
                    out.push(state.matmul(&c.narrow(0, t, 1)?.contiguous()?)?.squeeze(3)?);
                }
                pool.slice_set(&state.reshape((1, row))?.to_dtype(pool.dtype())?.contiguous()?, 0, slot as usize)?;
            }
            Ok(Tensor::cat(&out, 0)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Two sequences in one batch, then one more token each, against the
    /// recurrence written out; with one decay per head and one per column.
    #[test]
    fn keeps_a_state_per_sequence() -> Result<()> {
        let dev = Device::Cpu;
        let (n, h, r, k) = (7usize, 2usize, 3usize, 4usize);
        let value = |seed: usize| move |i: usize| (((i * 37 + seed * 11) % 23) as f32 - 11.0) / 12.0;
        let make = |seed, shape: &[usize]| Tensor::from_vec((0..shape.iter().product::<usize>()).map(value(seed)).collect::<Vec<f32>>(), shape, &dev);
        for per_column in [false, true] {
            let (a, b, c) = (make(1, &[n, h, r])?, make(2, &[n, h, k])?, make(3, &[n, h, k])?);
            let decay = if per_column { make(4, &[n, h, k])? } else { make(4, &[n, h])? }.abs()?;
            let (va, vb, vc) = (a.flatten_all()?.to_vec1::<f32>()?, b.flatten_all()?.to_vec1::<f32>()?, c.flatten_all()?.to_vec1::<f32>()?);
            let vd = decay.flatten_all()?.to_vec1::<f32>()?;
            // Tokens 0..3 and 5 are of sequence one, 3..5 and 6 of the other.
            let mut want = vec![0f32; n * h * r];
            for tokens in [vec![0, 1, 2, 5], vec![3, 4, 6]] {
                let mut s = vec![0f32; h * r * k];
                for t in tokens {
                    for x in 0..h * r * k {
                        let (hh, rr, kk) = (x / (r * k), x / k % r, x % k);
                        let d = if per_column { vd[(t * h + hh) * k + kk] } else { vd[t * h + hh] };
                        s[x] = d * s[x] + va[(t * h + hh) * r + rr] * vb[(t * h + hh) * k + kk];
                        want[(t * h + hh) * r + rr] += s[x] * vc[(t * h + hh) * k + kk];
                    }
                }
            }
            let slots = Tensor::new(&[2u32, 1], &dev)?;
            for dtype in [DType::F32, DType::F64] {
                // F64 states take the formulation of the devices without a kernel.
                let pool = Tensor::zeros((3, h * r * k), dtype, &dev)?;
                let part = |t: &Tensor, at, len| t.narrow(0, at, len)?.contiguous();
                let mut got = Vec::new();
                for (at, len) in [(0, 5), (5, 2)] {
                    let seqs = if at == 0 { Seqs::Packed { slots: &[2, 1], cu_seqlens: &[0, 3, 5] } } else { Seqs::Decode { slots: &slots } };
                    let y = linear_recurrence(&pool, seqs, &part(&a, at, len)?, &part(&b, at, len)?, &part(&decay, at, len)?, &part(&c, at, len)?)?;
                    got.extend(y.flatten_all()?.to_vec1::<f32>()?);
                }
                assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-5), "{dtype:?} {got:?} {want:?}");
            }
        }
        Ok(())
    }
}
