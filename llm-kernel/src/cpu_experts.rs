//! Sparse gated experts whose weights live in host RAM, run on the CPU.
//!
//! One call covers every host expert a layer needs for a step. Each token is
//! quantized once, `act(gate) * up` of all experts is one parallel region, and
//! `down` accumulates the weighted expert outputs directly, so a single
//! `[tokens, hidden]` result goes back to the accelerator. Running the experts
//! as separate matmuls costs several thread-pool barriers and copies each.
//!
//! Any two block formats may be mixed (`supports`); dot products are candle's
//! or, for the formats it only has scalar code for, `cpu_qgemv`'s.

use crate::cpu_qgemv;
use anyhow::{anyhow, bail, ensure, Result};
use candle_core::quantized::k_quants::{BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ5K, BlockQ6K, BlockQ8K, BlockQ8_0};
use candle_core::quantized::{GgmlDType, GgmlType, QTensor};
use std::borrow::Cow;
use std::ops::Range;

/// Formats these kernels multiply by.
pub fn supports(dt: GgmlDType) -> bool {
    use GgmlDType::*;
    cpu_qgemv::supports(dt) || matches!(dt, Q2K | Q3K | Q4K | Q5K | Q6K | Q4_0 | Q8_0)
}

/// Elementwise activation of the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    /// tanh-approximated GELU.
    Gelu,
    Relu2,
}

/// `act(g) * u`, in place of `g`. The plain loops vectorize.
fn gate(act: Act, g: &mut [f32], u: &[f32]) {
    match act {
        Act::Silu => g.iter_mut().zip(u).for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u),
        Act::Gelu => g.iter_mut().zip(u).for_each(|(g, u)| {
            let x = *g;
            *g = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh()) * u
        }),
        Act::Relu2 => g.iter_mut().zip(u).for_each(|(g, u)| *g = g.max(0.0) * g.max(0.0) * u),
    }
}

/// Rows of activations in the form a weight format multiplies with.
enum Rows {
    K(Vec<BlockQ8K>),
    Q8(Vec<BlockQ8_0>),
    Own(cpu_qgemv::XQ),
}

impl Rows {
    fn quantize(dt: GgmlDType, x: &[f32]) -> Self {
        fn all<T: GgmlType>(x: &[f32]) -> Vec<T> {
            let mut v = vec![T::zeros(); x.len() / T::BLCK_SIZE];
            T::from_float(x, &mut v);
            v
        }
        if cpu_qgemv::supports(dt) {
            Rows::Own(cpu_qgemv::quantize_x(x))
        } else if dt.block_size() == 256 {
            Rows::K(all(x))
        } else {
            Rows::Q8(all(x))
        }
    }
}

/// One `[n, k]` weight matrix in host RAM.
struct Mat<'a> {
    dt: GgmlDType,
    data: Cow<'a, [u8]>,
    n: usize,
    k: usize,
}

impl<'a> Mat<'a> {
    fn new(qt: &'a QTensor) -> Result<Self> {
        let (n, k) = qt.shape().dims2()?;
        let dt = qt.dtype();
        ensure!(supports(dt), "host experts: {dt:?} has no CPU kernel here");
        ensure!(qt.device().is_cpu(), "host experts: weight is not in host RAM");
        ensure!(k % dt.block_size() == 0, "host experts: width {k} is not a multiple of {dt:?}'s block");
        let data = qt.data()?;
        ensure!(data.len() >= n * (k / dt.block_size()) * dt.type_size(), "host experts: weight is too short");
        Ok(Self { dt, data, n, k })
    }

    /// `out[r - rows.start][i] = row r . x[pick[i]]`.
    fn dots(&self, rows: Range<usize>, x: &Rows, pick: &[u32], out: &mut [f32]) -> Result<()> {
        fn run<T: GgmlType>(data: &[u8], k: usize, rows: Range<usize>, x: &[T::VecDotType], pick: &[u32], out: &mut [f32]) -> Result<()> {
            let nb = k / T::BLCK_SIZE;
            let xb = k / T::VecDotType::BLCK_SIZE;
            // SAFETY: GGML blocks are plain integers and floats, valid for any
            // bytes; `align_to` returns a non-empty prefix if misaligned.
            let (pre, w, _) = unsafe { data.align_to::<T>() };
            ensure!(pre.is_empty(), "host experts: weight bytes are not aligned for their format");
            for (r, o) in rows.zip(out.chunks_mut(pick.len())) {
                let row = &w[r * nb..(r + 1) * nb];
                for (v, &p) in o.iter_mut().zip(pick) {
                    let p = p as usize;
                    *v = T::vec_dot(k, row, &x[p * xb..(p + 1) * xb]);
                }
            }
            Ok(())
        }
        let (d, k) = (&self.data[..], self.k);
        match (self.dt, x) {
            (GgmlDType::Q2K, Rows::K(x)) => run::<BlockQ2K>(d, k, rows, x, pick, out),
            (GgmlDType::Q3K, Rows::K(x)) => run::<BlockQ3K>(d, k, rows, x, pick, out),
            (GgmlDType::Q4K, Rows::K(x)) => run::<BlockQ4K>(d, k, rows, x, pick, out),
            (GgmlDType::Q5K, Rows::K(x)) => run::<BlockQ5K>(d, k, rows, x, pick, out),
            (GgmlDType::Q6K, Rows::K(x)) => run::<BlockQ6K>(d, k, rows, x, pick, out),
            (GgmlDType::Q4_0, Rows::Q8(x)) => run::<BlockQ4_0>(d, k, rows, x, pick, out),
            (GgmlDType::Q8_0, Rows::Q8(x)) => run::<BlockQ8_0>(d, k, rows, x, pick, out),
            (dt, Rows::Own(x)) if cpu_qgemv::supports(dt) => {
                cpu_qgemv::rows(dt, d, dt.type_size(), k / 32, x, pick, rows.start, out);
                Ok(())
            }
            (dt, _) => bail!("host experts: activations are not quantized for {dt:?}"),
        }
    }
}

/// One expert's matrices and the tokens routed to it, with their weights.
pub struct Job<'a> {
    pub gate: &'a QTensor,
    pub up: &'a QTensor,
    pub down: &'a QTensor,
    pub tokens: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Shared mutable output; every user writes ranges nobody else does.
struct Out(*mut f32, usize);
// SAFETY: only used through `slice`, whose callers hold disjoint ranges.
unsafe impl Sync for Out {}
impl Out {
    /// # Safety
    /// No other live slice may overlap `r`, and the buffer must outlive it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, r: Range<usize>) -> &mut [f32] {
        assert!(r.start <= r.end && r.end <= self.1);
        // SAFETY: in bounds (checked); exclusivity is the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(r.start), r.end - r.start) }
    }
}

/// Runs `f` over `0..items` on candle's CPU pool; the first error wins.
fn parallel(items: usize, f: impl Fn(usize) -> Result<()> + Sync) -> Result<()> {
    let failed = std::sync::Mutex::new(None);
    candle_core::utils::barrier_pool().execute_chunked(items, |range| {
        for i in range {
            if let Err(e) = f(i) {
                if let Ok(mut slot) = failed.lock() {
                    slot.get_or_insert(e);
                }
                return;
            }
        }
    });
    match failed.into_inner() {
        Ok(None) => Ok(()),
        Ok(Some(e)) => Err(e),
        Err(_) => Err(anyhow!("host experts: a worker panicked")),
    }
}

/// Weight rows one work item covers.
const ROWS: usize = 64;

/// `sum over jobs of weight * down(act(gate(x)) * up(x))` for every token of
/// `x` (`[tokens, hidden]`), as `[tokens, hidden]`.
pub fn run(jobs: &[Job<'_>], x: &[f32], hidden: usize, act: Act) -> Result<Vec<f32>> {
    ensure!(hidden > 0 && x.len() % hidden == 0, "host experts: {} values for width {hidden}", x.len());
    let mut out = vec![0f32; x.len()];
    let Some(first) = jobs.first() else { return Ok(out) };
    let tokens = x.len() / hidden;
    let mats: Vec<[Mat<'_>; 3]> =
        jobs.iter().map(|j| Ok([Mat::new(j.gate)?, Mat::new(j.up)?, Mat::new(j.down)?])).collect::<Result<_>>()?;
    let (g0, u0, d0) = (first.gate.dtype(), first.up.dtype(), first.down.dtype());
    let inner = mats[0][0].n;
    for ([g, u, d], j) in mats.iter().zip(jobs) {
        ensure!(
            (g.n, g.k, u.n, u.k, d.n, d.k) == (inner, hidden, inner, hidden, hidden, inner)
                && (g.dt, u.dt, d.dt) == (g0, u0, d0)
                && j.tokens.len() == j.weights.len()
                && j.tokens.iter().all(|&t| (t as usize) < tokens),
            "host experts: experts of one layer differ in shape or format"
        );
    }

    // Tokens, once per activation format.
    let quantize = |dt: GgmlDType, x: &[f32]| Rows::quantize(dt, x);
    let xg = quantize(g0, x);
    let same = cpu_qgemv::supports(g0) == cpu_qgemv::supports(u0) && g0.block_size() == u0.block_size();
    let xu = if same { None } else { Some(quantize(u0, x)) };

    // act(gate) * up, pairs of (token, expert) in job order.
    let mut start = Vec::with_capacity(jobs.len());
    let mut pairs = 0;
    for j in jobs {
        start.push(pairs);
        pairs += j.tokens.len();
    }
    let mut mid = vec![0f32; pairs * inner];
    let per = inner.div_ceil(ROWS);
    {
        let to = Out(mid.as_mut_ptr(), mid.len());
        parallel(jobs.len() * per, |i| {
            let (e, c) = (i / per, i % per);
            let rows = c * ROWS..((c + 1) * ROWS).min(inner);
            let (pick, n) = (&jobs[e].tokens, jobs[e].tokens.len());
            let mut a = vec![0f32; rows.len() * n];
            let mut b = vec![0f32; rows.len() * n];
            mats[e][0].dots(rows.clone(), &xg, pick, &mut a)?;
            mats[e][1].dots(rows.clone(), xu.as_ref().unwrap_or(&xg), pick, &mut b)?;
            gate(act, &mut a, &b);
            for p in 0..n {
                let at = (start[e] + p) * inner;
                // SAFETY: (pair, rows) belongs to this work item alone.
                let o = unsafe { to.slice(at + rows.start..at + rows.end) };
                for (v, line) in o.iter_mut().zip(a.chunks(n)) {
                    *v = line[p];
                }
            }
            Ok(())
        })?;
    }

    let xd = Rows::quantize(d0, &mid);
    let to = Out(out.as_mut_ptr(), out.len());
    let picks: Vec<Vec<u32>> = jobs.iter().zip(&start).map(|(j, &s)| (s as u32..(s + j.tokens.len()) as u32).collect()).collect();
    parallel(hidden.div_ceil(ROWS), |c| {
        let rows = c * ROWS..((c + 1) * ROWS).min(hidden);
        for ((m, j), pick) in mats.iter().zip(jobs).zip(&picks) {
            let n = pick.len();
            let mut y = vec![0f32; rows.len() * n];
            m[2].dots(rows.clone(), &xd, pick, &mut y)?;
            for (p, (&t, &w)) in j.tokens.iter().zip(&j.weights).enumerate() {
                let at = t as usize * hidden;
                // SAFETY: columns `rows` of every token belong to this item.
                let o = unsafe { to.slice(at + rows.start..at + rows.end) };
                for (v, line) in o.iter_mut().zip(y.chunks(n)) {
                    *v += w * line[p];
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor, D};

    #[test]
    fn matches_dequantized_experts() -> Result<()> {
        let dev = Device::Cpu;
        let (h, inner, tokens) = (256usize, 512usize, 5usize);
        let mut s = 3u32;
        let mut rand = |r: usize, c: usize| -> Result<Tensor> {
            let v: Vec<f32> = (0..r * c)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (s >> 16) as f32 / 32768.0 - 1.0
                })
                .collect();
            Ok(Tensor::from_vec(v, (r, c), &dev)?)
        };
        let x = rand(tokens, h)?;
        use GgmlDType::*;
        for (gd, ud, dd) in [(Q4K, Q4K, Q5_1), (Q6K, Q5K, Q4_0), (Q5_0, Q5_0, Q4K), (Q8_0, Q4_0, Q4_1), (Q8_0, Q4K, Q8_0)] {
            let mut ex = Vec::new();
            for _ in 0..3 {
                let q = |t: Tensor, dt| -> Result<QTensor> { Ok(QTensor::quantize(&(t * 0.1)?, dt)?) };
                ex.push([q(rand(inner, h)?, gd)?, q(rand(inner, h)?, ud)?, q(rand(h, inner)?, dd)?]);
            }
            // Token 4 is routed nowhere; expert 1 has one token.
            let route: [(&[u32], &[f32]); 3] = [(&[0, 1, 3], &[0.5, 0.25, 1.0]), (&[1], &[0.75]), (&[0, 2, 3], &[0.5, 1.0, 0.1])];
            let jobs: Vec<Job> = ex
                .iter()
                .zip(route)
                .map(|([g, u, d], (t, w))| Job { gate: g, up: u, down: d, tokens: t.to_vec(), weights: w.to_vec() })
                .collect();
            for (act, f) in [
                (Act::Silu, (|t| candle_nn::ops::silu(t)) as fn(&Tensor) -> candle_core::Result<Tensor>),
                (Act::Gelu, |t| t.gelu()),
                (Act::Relu2, |t| t.relu()?.sqr()),
            ] {
                let mut want = vec![vec![0f32; h]; tokens];
                for ([g, u, d], (ts, ws)) in ex.iter().zip(route) {
                    let mul = |x: &Tensor, q: &QTensor| -> Result<Tensor> { Ok(x.matmul(&q.dequantize(&dev)?.t()?)?) };
                    let y = mul(&(f(&mul(&x, g)?)? * mul(&x, u)?)?, d)?.to_vec2::<f32>()?;
                    for (&t, w) in ts.iter().zip(ws) {
                        want[t as usize].iter_mut().zip(&y[t as usize]).for_each(|(o, v)| *o += w * v);
                    }
                }
                let got = run(&jobs, &x.flatten_all()?.to_vec1::<f32>()?, h, act)?;
                let want = Tensor::new(want, &dev)?;
                let err = (Tensor::from_vec(got, (tokens, h), &dev)? - &want)?.sqr()?.sum(D::Minus1)?.sum(0)?.to_scalar::<f32>()?;
                let size = want.sqr()?.sum_all()?.to_scalar::<f32>()?;
                assert!((err / size).sqrt() < 0.03, "{gd:?}/{ud:?}/{dd:?} {act:?}: relative error {}", (err / size).sqrt());
            }
        }
        Ok(())
    }
}
