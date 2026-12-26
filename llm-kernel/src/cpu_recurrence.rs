//! The two stateful building blocks of recurrent layers on the CPU, for any
//! layer that combines them: a linear recurrence described by its terms
//! ([`Recurrence`]), and a causal convolution. Both update their state pool
//! in place, one worker per head or run of channels, instead of building new
//! tensors per token.

use anyhow::{ensure, Result};
use candle_core::{CpuStorage, DType, Layout, Tensor};

use crate::cpu_simd::{per_cpu, silu};
use crate::ssm_conv::Seqs;

/// Whether these kernels take a state pool: on the CPU, in F32.
/// `LLM_FUSED_SSM=0` selects the tensor formulation.
pub fn ok(pool: &Tensor) -> bool {
    pool.device().is_cpu() && pool.dtype() == DType::F32 && std::env::var("LLM_FUSED_SSM").as_deref() != Ok("0")
}

/// Slots and token boundaries of a batch on the host.
fn sequences(seqs: Seqs<'_>) -> Result<(Vec<u32>, Vec<usize>)> {
    Ok(match seqs {
        Seqs::Decode { slots } => {
            let s = slots.to_vec1::<u32>()?;
            let cu = (0..=s.len()).collect();
            (s, cu)
        }
        Seqs::Packed { slots, cu_seqlens } => (slots.to_vec(), cu_seqlens.iter().map(|&c| c as usize).collect()),
    })
}

fn floats(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
}

/// Runs `f` on a pool's values, in place.
fn edit(pool: &Tensor, f: impl Fn(&mut [f32])) -> Result<()> {
    struct Edit<F>(F);
    impl<F: Fn(&mut [f32])> candle_core::InplaceOp1 for Edit<F> {
        fn name(&self) -> &'static str {
            "ssm-state"
        }
        fn cpu_fwd(&self, s: &mut CpuStorage, l: &Layout) -> candle_core::Result<()> {
            let CpuStorage::F32(v) = s else { candle_core::bail!("the state pool is not F32") };
            let Some((a, b)) = l.contiguous_offsets() else { candle_core::bail!("the state pool is not contiguous") };
            (self.0)(&mut v[a..b]);
            Ok(())
        }
    }
    Ok(pool.inplace_op1(&Edit(f))?)
}

/// A buffer whose disjoint parts several workers write.
struct Shared(*mut f32, usize);
// SAFETY: every use takes parts no other worker touches (see `part`).
unsafe impl Sync for Shared {}

impl Shared {
    fn new(v: &mut [f32]) -> Self {
        Self(v.as_mut_ptr(), v.len())
    }

    /// # Safety
    /// No other live reference overlaps `at..at + len`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: usize, len: usize) -> &mut [f32] {
        assert!(at + len <= self.1, "state or output out of range");
        // SAFETY: in range as just checked, and unaliased by contract.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), len) }
    }
}

/// Checks that a batch's slots are distinct rows of the pool and its token
/// ranges ascend within `n`, which makes the workers' parts disjoint.
fn check(slots: &[u32], cu: &[usize], capacity: usize, n: usize) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    ensure!(slots.iter().all(|&s| (s as usize) < capacity && seen.insert(s)), "state slots {slots:?} repeat or exceed {capacity}");
    ensure!(cu.len() == slots.len() + 1 && cu.windows(2).all(|w| w[0] <= w[1]) && cu.last().is_none_or(|&e| e <= n), "bad sequence bounds {cu:?} for {n} tokens");
    Ok(())
}

/// A linear recurrence over a per-sequence state `S` `[heads, R, C]`. For each
/// token and head:
///
/// ```text
/// b' = b                         or, corrected:  beta * (b - decay * S^T a)
/// S  = decay * S + a b'^T
/// out = S^T q  (`Read::Rows`)    or  S c  (`Read::Cols`)
/// ```
///
/// State-space and linear-attention layers are settings of it: the gated
/// delta rule corrects and reads rows; Mamba-2 reads columns; gated linear
/// attention and retention read rows without correcting; Mamba-1 has one
/// head per channel (`R = 1`) and a decay per column; Kimi delta attention is
/// the gated delta rule with a decay per row.
pub struct Recurrence<'a> {
    /// `[N, H, R]`
    pub a: &'a Tensor,
    /// `[N, H, C]`
    pub b: &'a Tensor,
    /// `[N, H]`, or `[N, H, C]` for a decay of its own per column.
    pub decay: &'a Tensor,
    /// `decay` is `[N, H, R]`, one per row, instead.
    pub decay_by_row: bool,
    /// `beta` `[N, H]`: replace what the state already predicts for `a`
    /// instead of adding to it.
    pub correct: Option<&'a Tensor>,
    pub read: Read<'a>,
}

pub enum Read<'a> {
    /// `q` `[N, H, R]`; the output is `[N, H, C]`.
    Rows(&'a Tensor),
    /// `c` `[N, H, C]`; the output is `[N, H, R]`.
    Cols(&'a Tensor),
}

per_cpu! {
    /// `pred += S^T a`
    fn predict(s: &[f32], a: &[f32], pred: &mut [f32]) {
        for (row, &a) in s.chunks_exact(pred.len()).zip(a) {
            for (p, r) in pred.iter_mut().zip(row) {
                *p += a * r;
            }
        }
    }
}

per_cpu! {
    /// `S = decay * S + a b^T`, `out += S^T q`
    fn update_read_rows(s: &mut [f32], a: &[f32], b: &[f32], decay: &[f32], q: &[f32], out: &mut [f32]) {
        let n = b.len();
        let (decay, out) = (&decay[..n], &mut out[..n]);
        for ((row, &a), &q) in s.chunks_exact_mut(n).zip(a).zip(q) {
            for j in 0..n {
                let v = decay[j] * row[j] + a * b[j];
                row[j] = v;
                out[j] += q * v;
            }
        }
    }
}

per_cpu! {
    /// `S = decay * S + a b^T`, `out = S c`
    fn update_read_cols(s: &mut [f32], a: &[f32], b: &[f32], decay: &[f32], c: &[f32], out: &mut [f32]) {
        const LANES: usize = 16;
        let ((bs, b_rest), (cs, c_rest), (ds, d_rest)) = (b.as_chunks::<LANES>(), c.as_chunks::<LANES>(), decay.as_chunks::<LANES>());
        for ((row, &a), o) in s.chunks_exact_mut(b.len()).zip(a).zip(out) {
            let mut acc = [0f32; LANES];
            let (rows, rest) = row.as_chunks_mut::<LANES>();
            for (((r, b), c), d) in rows.iter_mut().zip(bs).zip(cs).zip(ds) {
                for j in 0..LANES {
                    r[j] = d[j] * r[j] + a * b[j];
                    acc[j] += r[j] * c[j];
                }
            }
            let mut sum = 0f32;
            for (((r, b), c), d) in rest.iter_mut().zip(b_rest).zip(c_rest).zip(d_rest) {
                *r = d * *r + a * b;
                sum += *r * c;
            }
            for a in acc {
                sum += a;
            }
            *o = sum;
        }
    }
}

/// Runs `r` over a batch, advancing each sequence's row of `pool`
/// (`[capacity, H * R * C]`).
pub fn recurrence(pool: &Tensor, seqs: Seqs<'_>, r: &Recurrence<'_>) -> Result<Tensor> {
    let ((n, h, rows), (_, _, cols)) = (r.a.dims3()?, r.b.dims3()?);
    let (per_row, per_column) = (r.decay_by_row, r.decay.rank() == 3 && !r.decay_by_row);
    let (reads, width, by_rows) = match r.read {
        Read::Rows(q) => (q, cols, true),
        Read::Cols(c) => (c, rows, false),
    };
    ensure!(
        r.b.dims() == [n, h, cols]
            && if per_row { r.decay.dims() == [n, h, rows] } else { r.decay.dims() == [n, h] || r.decay.dims() == [n, h, cols] }
            && r.correct.is_none_or(|b| b.dims() == [n, h])
            && reads.dims() == [n, h, if by_rows { rows } else { cols }],
        "recurrence: shapes disagree: a {:?}, b {:?}, decay {:?}, read {:?}", r.a.dims(), r.b.dims(), r.decay.dims(), reads.dims()
    );
    let (capacity, row) = pool.dims2()?;
    ensure!(row == h * rows * cols && row > 0, "recurrence: state row {row} is not {h} heads of {rows}x{cols}");
    let (slots, cu) = sequences(seqs)?;
    check(&slots, &cu, capacity, n)?;
    let (a, b, decay, reads) = (floats(r.a)?, floats(r.b)?, floats(r.decay)?, floats(reads)?);
    let beta = r.correct.map(floats).transpose()?;
    let read_len = if by_rows { rows } else { cols };
    let mut out = vec![0f32; n * h * width];
    let to = &Shared::new(&mut out);
    edit(pool, |state| {
        let state = &Shared::new(state);
        candle_core::utils::barrier_pool().execute_chunked(slots.len() * h, |items| {
            let (mut fixed, mut even) = (vec![0f32; cols], vec![0f32; cols]);
            for item in items {
                let (i, head) = (item / h, item % h);
                // SAFETY: slots are distinct, so this head's state belongs to
                // this item alone.
                let s = unsafe { state.part(slots[i] as usize * row + head * rows * cols, rows * cols) };
                for t in cu[i]..cu[i + 1] {
                    let at = t * h + head;
                    let (a, mut b) = (&a[at * rows..][..rows], &b[at * cols..][..cols]);
                    let decay = if per_row {
                        for (row, d) in s.chunks_exact_mut(cols).zip(&decay[at * rows..][..rows]) {
                            row.iter_mut().for_each(|x| *x *= d);
                        }
                        even.fill(1.0);
                        &even
                    } else if per_column {
                        &decay[at * cols..][..cols]
                    } else {
                        even.fill(decay[at]);
                        &even
                    };
                    if let Some(beta) = &beta {
                        fixed.fill(0.0);
                        predict(s, a, &mut fixed);
                        for ((p, b), d) in fixed.iter_mut().zip(b).zip(decay) {
                            *p = beta[at] * (b - d * *p);
                        }
                        b = &fixed;
                    }
                    let read = &reads[at * read_len..][..read_len];
                    // SAFETY: tokens of sequences do not overlap, so neither
                    // do the outputs of (token, head).
                    let o = unsafe { to.part(at * width, width) };
                    if by_rows {
                        update_read_rows(s, a, b, decay, read, o);
                    } else {
                        update_read_cols(s, a, b, decay, read, o);
                    }
                }
            }
        });
    })?;
    Ok(Tensor::from_vec(out, (n, h, width), pool.device())?)
}

per_cpu! {
    fn mul_add(out: &mut [f32], x: &[f32], w: &[f32]) {
        for ((o, x), w) in out.iter_mut().zip(x).zip(w) {
            *o += x * w;
        }
    }
}

/// `ssm_conv::causal_conv1d` for `x` `[N, C]`, `w` `[K, C]`, `K > 1`.
pub(crate) fn conv(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, pool: &Tensor, seqs: Seqs<'_>, act: bool) -> Result<Tensor> {
    /// Channels per work item.
    const RUN: usize = 512;
    let (n, c) = x.dims2()?;
    let (kernel, _) = w.dims2()?;
    let pad = kernel - 1;
    let (capacity, row) = pool.dims2()?;
    ensure!(w.dims() == [kernel, c] && row == pad * c && bias.is_none_or(|b| b.elem_count() == c), "causal convolution: shapes disagree");
    let (slots, cu) = sequences(seqs)?;
    check(&slots, &cu, capacity, n)?;
    let (x, w, bias) = (floats(x)?, floats(w)?, bias.map(floats).transpose()?);
    let mut out = vec![0f32; n * c];
    let to = &Shared::new(&mut out);
    edit(pool, |state| {
        let state = &Shared::new(state);
        candle_core::utils::barrier_pool().execute_chunked(c.div_ceil(RUN), |runs| {
            for run in runs {
                let (from, len) = (run * RUN, RUN.min(c - run * RUN));
                for (i, &slot) in slots.iter().enumerate() {
                    let (start, end) = (cu[i], cu[i + 1]);
                    // The sequence's earlier inputs, oldest first.
                    let mut past = vec![0f32; pad * len];
                    for (p, past) in past.chunks_exact_mut(len).enumerate() {
                        // SAFETY: slots are distinct and channel runs do not
                        // overlap: these values belong to this item alone.
                        past.copy_from_slice(unsafe { state.part(slot as usize * row + p * c + from, len) });
                    }
                    // Input `at` positions after the oldest kept one.
                    let input = |at: usize| match at.checked_sub(pad) {
                        Some(t) => &x[(start + t) * c + from..][..len],
                        None => &past[at * len..][..len],
                    };
                    for t in 0..end - start {
                        // SAFETY: as above, for this token's channels.
                        let o = unsafe { to.part((start + t) * c + from, len) };
                        for k in 0..kernel {
                            mul_add(o, input(t + k), &w[k * c + from..][..len]);
                        }
                        if let Some(b) = &bias {
                            o.iter_mut().zip(&b[from..]).for_each(|(o, b)| *o += b);
                        }
                        if act {
                            silu(o);
                        }
                    }
                    for p in 0..pad {
                        // SAFETY: as above; `past` is a copy.
                        unsafe { state.part(slot as usize * row + p * c + from, len) }.copy_from_slice(input(end - start + p));
                    }
                }
            }
        });
    })?;
    Ok(Tensor::from_vec(out, (n, c), pool.device())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn randn(shape: &[usize]) -> Tensor {
        Tensor::randn(0f32, 1.0, shape, &Device::Cpu).unwrap()
    }

    fn close(what: &str, a: &Tensor, b: &Tensor) {
        let d = (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        let m = b.abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(d <= 2e-5 * m.max(1.0), "{what}: differs by {d} at size {m}");
    }

    /// Two sequences and an empty one, in slots out of order.
    const SLOTS: [u32; 3] = [2, 0, 3];
    const CU: [u32; 4] = [0, 5, 5, 6];

    /// Both forms of a batch: packed prompts, then one token each.
    fn both(n: usize, run: impl Fn(Seqs<'_>, usize)) {
        assert_eq!(n, CU[3] as usize);
        run(Seqs::Packed { slots: &SLOTS, cu_seqlens: &CU }, n);
        let slots = Tensor::new(&SLOTS, &Device::Cpu).unwrap();
        run(Seqs::Decode { slots: &slots }, 3);
    }

    /// Every combination of terms against the definition, value by value.
    #[test]
    fn every_recurrence_matches_its_definition() {
        for (h, rows, cols) in [(3, 8, 37), (4, 24, 24), (40, 1, 16)] {
            for (corrected, by_rows, per_column, per_row) in (0..12).map(|m| (m & 1 != 0, m & 2 != 0, m / 4 == 1, m / 4 == 2)) {
                both(6, |seqs, n| {
                    let state = randn(&[4, h * rows * cols]);
                    let pool = state.copy().unwrap();
                    let (ta, tb) = ((randn(&[n, h, rows]) * 0.3).unwrap(), randn(&[n, h, cols]));
                    let tr = randn(&[n, h, if by_rows { rows } else { cols }]);
                    let shape: &[usize] = if per_column { &[n, h, cols] } else if per_row { &[n, h, rows] } else { &[n, h] };
                    let (td, tbeta) = (candle_nn::ops::sigmoid(&randn(shape)).unwrap(), candle_nn::ops::sigmoid(&randn(&[n, h])).unwrap());
                    let r = Recurrence {
                        a: &ta,
                        b: &tb,
                        decay: &td,
                        decay_by_row: per_row,
                        correct: corrected.then_some(&tbeta),
                        read: if by_rows { Read::Rows(&tr) } else { Read::Cols(&tr) },
                    };
                    let got = recurrence(&pool, seqs, &r).unwrap();
                    let v = |t: &Tensor| floats(t).unwrap();
                    let (a, b, d, beta, read, mut st) = (v(&ta), v(&tb), v(&td), v(&tbeta), v(&tr), state.to_vec2::<f32>().unwrap());
                    let width = if by_rows { cols } else { rows };
                    let mut want = vec![0f32; n * h * width];
                    let (slots, cu) = sequences(seqs).unwrap();
                    for (i, &slot) in slots.iter().enumerate() {
                        for at in cu[i] * h..cu[i + 1] * h {
                            let s = &mut st[slot as usize][at % h * rows * cols..][..rows * cols];
                            for c in 0..cols {
                                let decay = |r: usize| if per_column { d[at * cols + c] } else if per_row { d[at * rows + r] } else { d[at] };
                                let mut b = b[at * cols + c];
                                if corrected {
                                    let known: f32 = (0..rows).map(|r| decay(r) * s[r * cols + c] * a[at * rows + r]).sum();
                                    b = beta[at] * (b - known);
                                }
                                for r in 0..rows {
                                    let e = &mut s[r * cols + c];
                                    *e = decay(r) * *e + a[at * rows + r] * b;
                                    let (o, x) = if by_rows { (c, read[at * rows + r]) } else { (r, read[at * cols + c]) };
                                    want[at * width + o] += *e * x;
                                }
                            }
                        }
                    }
                    let what = format!("{h}x{rows}x{cols} corrected={corrected} by_rows={by_rows} per_column={per_column} per_row={per_row}");
                    close(&what, &got, &Tensor::from_vec(want, (n, h, width), &Device::Cpu).unwrap());
                    close(&what, &pool, &Tensor::new(st, &Device::Cpu).unwrap());
                });
            }
        }
    }

    #[test]
    fn a_slot_used_twice_is_refused() {
        let (t, s) = (randn(&[2, 4, 8]), randn(&[2, 4]));
        let r = Recurrence { a: &t, b: &t, decay: &s, decay_by_row: false, correct: None, read: Read::Rows(&t) };
        let twice = Seqs::Packed { slots: &[1, 1], cu_seqlens: &[0, 1, 2] };
        assert!(recurrence(&randn(&[4, 4 * 64]), twice, &r).is_err());
    }

    #[test]
    fn convolution_matches_the_tensor_form() {
        for (kernel, c, act, with_bias) in [(4, 1100, true, false), (2, 40, false, true), (7, 513, true, true)] {
            both(6, |seqs, n| {
                let state = randn(&[4, (kernel - 1) * c]);
                let (a, b) = (state.copy().unwrap(), state.copy().unwrap());
                let (x, w, bias) = (randn(&[n, c]), randn(&[kernel, c]), randn(&[c]));
                let bias = with_bias.then_some(&bias);
                let got = conv(&x, &w, bias, &a, seqs, act).unwrap();
                close("output", &got, &crate::ssm_conv::compose(&x, &w, bias, Some(&b), seqs, act).unwrap());
                close("state", &a, &b);
            });
        }
    }
}
