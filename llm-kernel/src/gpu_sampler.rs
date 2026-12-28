//! Batched on-device sampling.
//!
//! Same semantics as `sampler::sample_logits` (repetition penalty ->
//! temperature -> top-k -> top-p -> draw), executed as tensor ops over the
//! whole `[rows, vocab]` batch on whatever device the logits live on, so only
//! one token id per sequence crosses to the host.
//!
//! No sort is needed (candle's sort cannot handle 100k+ vocabularies):
//! - top-k keeps `p >= t_k`, where `t_k` (the k-th largest probability) is
//!   found by per-row bisection on `count(p >= t) >= k`;
//! - top-p keeps `p >= t_p`, the largest threshold whose kept mass still
//!   reaches `top_p` (bisection on `mass(p >= t) >= top_p`) - exactly the
//!   "smallest descending prefix reaching top_p" set of the CPU sampler;
//! - the draw is Gumbel-max: `argmax(log p + G)`, `G = -log(-log U)`, an exact
//!   sample from the (renormalized) kept distribution.
//! Launch count is independent of the batch size.

use anyhow::Result;
use candle_core::{DType, Tensor, D};

use crate::SampleParams;

/// Bisection steps for the top-k / top-p thresholds (2^-30 of the range).
const BISECT_STEPS: usize = 30;

/// Per-row threshold `t` in `[0, max(p)]`: the largest `t` with
/// `score(p >= t) >= target`. `score` is a count (top-k) or mass (top-p).
fn bisect_threshold(p: &Tensor, target: &Tensor, use_mass: bool) -> Result<Tensor> {
    let mut lo = p.zeros_like()?.narrow(1, 0, 1)?.contiguous()?; // satisfies the predicate
    let mut hi = p.max_keepdim(1)?; // max(p): keeps >= 1 token, may fail the target
    for _ in 0..BISECT_STEPS {
        let mid = ((&lo + &hi)? * 0.5)?;
        let keep = p.broadcast_ge(&mid)?.to_dtype(DType::F32)?;
        let score = if use_mass { (keep * p)?.sum_keepdim(1)? } else { keep.sum_keepdim(1)? };
        let ok = score.ge(target)?; // [rows, 1] u8
        lo = ok.where_cond(&mid, &lo)?;
        hi = ok.where_cond(&hi, &mid)?;
    }
    // `hi` itself may satisfy the predicate (e.g. top-k with k=1): prefer it.
    let keep_hi = p.broadcast_ge(&hi)?.to_dtype(DType::F32)?;
    let score_hi = if use_mass { (keep_hi * p)?.sum_keepdim(1)? } else { keep_hi.sum_keepdim(1)? };
    Ok(score_hi.ge(target)?.where_cond(&hi, &lo)?)
}

fn has_top_k(q: &SampleParams, vocab: usize) -> bool {
    q.top_k > 0 && q.top_k < vocab
}

/// Gumbel noise from uniform values. The uniform is kept inside (0, 1): cuRAND
/// draws from (0, 1], and a 1.0 would make infinite noise, which picks its
/// token however improbable that token is.
fn gumbel(u: &Tensor) -> Result<Tensor> {
    Ok(u.maximum(1e-10f32)?.minimum(1.0 - f32::EPSILON / 2.0)?.log()?.neg()?.log()?.neg()?)
}

/// Scales the rows marked in `on` to a total of 1. The others stay as they
/// are: a row's cutoffs may not depend on what another row asked for.
fn renormalize(p: &Tensor, on: &[bool]) -> Result<Tensor> {
    if !on.contains(&true) {
        return Ok(p.clone());
    }
    let on = Tensor::from_vec(on.iter().map(|&b| u8::from(b)).collect::<Vec<_>>(), (on.len(), 1), p.device())?;
    let sum = p.sum_keepdim(1)?;
    Ok(p.broadcast_div(&on.where_cond(&sum, &sum.ones_like()?)?)?)
}

/// Zeroes what each row's top-k, then its top-p, cuts off (whole vocabulary).
fn truncate(mut p: Tensor, params: &[&SampleParams]) -> Result<Tensor> {
    let (n, vocab) = p.dims2()?;
    // `None`: the row has no such limit, so its threshold is 0 and keeps all.
    let cut = |p: &Tensor, limit: Vec<Option<f32>>, use_mass: bool| -> Result<Tensor> {
        let on: Vec<f32> = limit.iter().map(|l| if l.is_some() { 1.0 } else { 0.0 }).collect();
        let target: Vec<f32> = limit.into_iter().map(|l| l.unwrap_or(0.0)).collect();
        let t = bisect_threshold(p, &Tensor::from_vec(target, (n, 1), p.device())?, use_mass)?;
        let t = (t * Tensor::from_vec(on, (n, 1), p.device())?)?;
        Ok((p * p.broadcast_ge(&t)?.to_dtype(DType::F32)?)?)
    };
    let top_k: Vec<bool> = params.iter().map(|q| has_top_k(q, vocab)).collect();
    if top_k.contains(&true) {
        let ks = params.iter().zip(&top_k).map(|(q, &on)| on.then_some(q.top_k as f32)).collect();
        p = renormalize(&cut(&p, ks, false)?, &top_k)?;
    }
    if params.iter().any(|q| q.top_p < 1.0) {
        let ps = params.iter().map(|q| (q.top_p < 1.0).then_some(q.top_p.max(0.0))).collect();
        p = cut(&p, ps, true)?;
    }
    Ok(p)
}

/// [`truncate`] by rank on the top-`m` candidates `[rows, m]`, sorted from the
/// most probable (exact CPU-sampler semantics). Values are shares of the whole
/// distribution, so top-p also counts the mass outside the candidates.
fn truncate_candidates(cand_p: &Tensor, params: &[SampleParams], vocab: usize) -> Result<Tensor> {
    let (rows, m) = cand_p.dims2()?;
    let dev = cand_p.device();
    let ranks = Tensor::arange(0u32, m as u32, dev)?.to_dtype(DType::F32)?.unsqueeze(0)?;
    let top_k: Vec<bool> = params.iter().map(|q| has_top_k(q, vocab)).collect();
    let ks: Vec<f32> = params.iter().zip(&top_k).map(|(q, &on)| if on { q.top_k as f32 } else { m as f32 }).collect();
    let k = Tensor::from_vec(ks, (rows, 1), dev)?;
    let cp = renormalize(&(cand_p * ranks.broadcast_lt(&k)?.to_dtype(DType::F32)?)?, &top_k)?;
    let tps: Vec<f32> = params.iter().map(|q| if q.top_p < 1.0 { q.top_p.max(0.0) } else { 2.0 }).collect();
    let tp = Tensor::from_vec(tps, (rows, 1), dev)?;
    // Keep token i iff the mass strictly before it is < top_p.
    let before = (cp.cumsum(1)? - &cp)?;
    Ok((&cp * before.broadcast_lt(&tp)?.to_dtype(DType::F32)?)?)
}

/// Sample one token per row. `logits`: `[rows, vocab]` (any float dtype);
/// `params[r]` / `history[r]` belong to row `r` (history only matters when the
/// repetition penalty is active).
pub fn sample_rows(logits: &Tensor, params: &[SampleParams], history: &[Vec<u32>]) -> Result<Vec<u32>> {
    let (rows, vocab) = logits.dims2()?;
    let dev = logits.device().clone();
    let mut l = logits.to_dtype(DType::F32)?.contiguous()?;

    // Repetition penalty: gather each row's unique history tokens, rescale,
    // scatter back - one gather + one scatter for the whole batch.
    let mut flat_idx: Vec<u32> = Vec::new();
    let mut pen: Vec<f32> = Vec::new();
    for (r, p) in params.iter().enumerate() {
        if p.repetition_penalty <= 0.0 || p.repetition_penalty == 1.0 {
            continue;
        }
        let mut toks: Vec<u32> = history.get(r).cloned().unwrap_or_default();
        toks.sort_unstable();
        toks.dedup();
        for t in toks.into_iter().filter(|&t| (t as usize) < vocab) {
            flat_idx.push((r * vocab) as u32 + t);
            pen.push(p.repetition_penalty);
        }
    }
    if !flat_idx.is_empty() {
        let n = flat_idx.len();
        let idx = Tensor::from_vec(flat_idx, n, &dev)?;
        let pen = Tensor::from_vec(pen, n, &dev)?;
        let flat = l.flatten_all()?.contiguous()?;
        let v = flat.gather(&idx, 0)?;
        let v = v.gt(0.0)?.where_cond(&(&v / &pen)?, &(&v * &pen)?)?;
        flat.scatter_set(&idx, &v, 0)?;
        l = flat.reshape((rows, vocab))?;
    }

    // NaN logits count as zero probability (same as the CPU sampler).
    let l = l.ne(&l)?.where_cond(&Tensor::full(f32::NEG_INFINITY, (rows, vocab), &dev)?, &l)?;

    // Rows that are greedy after the penalty (temperature ~ 0) are argmax.
    let temps: Vec<f32> = params.iter().map(|p| if p.temperature <= 1e-5 { 1.0 } else { p.temperature }).collect();
    let greedy: Vec<bool> = params.iter().map(|p| p.temperature <= 1e-5).collect();
    let argmax: Vec<u32> = l.argmax(D::Minus1)?.to_dtype(DType::U32)?.to_vec1()?;
    if greedy.iter().all(|&g| g) {
        return Ok(argmax);
    }

    let t = Tensor::from_vec(temps, (rows, 1), &dev)?;
    let p = candle_nn::ops::softmax_last_dim(&l.broadcast_div(&t)?)?;

    let truncating: Vec<bool> = params.iter().map(|q| (q.top_k > 0 && q.top_k < vocab) || q.top_p < 1.0).collect();
    let mut out: Vec<u32> = argmax.clone();

    // Fast exact path: the global top-M candidates per row decide top-k
    // (k <= M) and any nucleus whose mass is reached within them.
    let m = TOP_M.min(vocab);
    let mut needs_full = vec![false; rows];
    if truncating.iter().any(|&t| t) {
        let (cand_p, cand_i) = top_m(&p, m)?; // [rows, m] desc, [rows, m] u32
        let mass: Vec<f32> = cand_p.sum_keepdim(1)?.squeeze(1)?.to_vec1()?;
        for r in 0..rows {
            let q = &params[r];
            let k_ok = q.top_k == 0 || q.top_k >= vocab || q.top_k <= m;
            let p_ok = q.top_p >= 1.0 || (q.top_k > 0 && q.top_k <= m) || mass[r] >= q.top_p;
            needs_full[r] = truncating[r] && !(k_ok && p_ok);
        }
        let cp = truncate_candidates(&cand_p, params, vocab)?;
        let g = gumbel(&Tensor::rand(0f32, 1f32, (rows, m), &dev)?)?;
        let pick = (cp.log()? + g)?.argmax_keepdim(1)?;
        let drawn: Vec<u32> = cand_i.gather(&pick.contiguous()?, 1)?.squeeze(1)?.to_vec1()?;
        for r in 0..rows {
            if truncating[r] && !needs_full[r] && !greedy[r] {
                out[r] = drawn[r];
            }
        }
    }

    // Exact full-vocabulary path: rows without truncation (plain temperature
    // sampling) and the rare rows the candidate set cannot decide.
    let full_rows: Vec<usize> = (0..rows).filter(|&r| !greedy[r] && (!truncating[r] || needs_full[r])).collect();
    if !full_rows.is_empty() {
        let idx = Tensor::from_vec(full_rows.iter().map(|&r| r as u32).collect::<Vec<_>>(), full_rows.len(), &dev)?;
        let fparams: Vec<&SampleParams> = full_rows.iter().map(|&r| &params[r]).collect();
        let fp = truncate(p.index_select(&idx, 0)?, &fparams)?;
        let g = gumbel(&Tensor::rand(0f32, 1f32, (full_rows.len(), vocab), &dev)?)?;
        let drawn: Vec<u32> = (fp.log()? + g)?.argmax(D::Minus1)?.to_dtype(DType::U32)?.to_vec1()?;
        for (k, &r) in full_rows.iter().enumerate() {
            out[r] = drawn[k];
        }
    }
    Ok(out)
}

/// Candidate-set size for the exact fast path.
const TOP_M: usize = 256;
/// Sort width per chunk (kept within one block's shared memory).
const CHUNK: usize = 8192;
/// The same on Metal. Candle starts a thread per value in one group there, which
/// has 1024 at most: a longer row is not refused but comes back as zeros.
const METAL_CHUNK: usize = 1024;

/// Exact global top-`m` per row via chunked sorts: every chunk keeps its
/// top-`m`, so what is left always contains the row's true top-`m`, until it
/// fits one chunk. Returns (values desc `[rows, m]`, indices `[rows, m]` u32).
fn top_m(p: &Tensor, m: usize) -> Result<(Tensor, Tensor)> {
    let rows = p.dim(0)?;
    let dev = p.device();
    let chunk = if dev.is_metal() { METAL_CHUNK } else { CHUNK };
    anyhow::ensure!(2 * m <= chunk, "the {m} likeliest tokens cannot be found with sorts of {chunk}");
    let mut vals = p.contiguous()?;
    // Where `vals` were in `p`; `None` while they are `p` itself.
    let mut at: Option<Tensor> = None;
    while vals.dim(1)? > chunk {
        let width = vals.dim(1)?;
        let n = width.div_ceil(chunk);
        let pad = n * chunk - width;
        if pad > 0 {
            // Probabilities are >= 0, so -1 padding always sorts last.
            vals = Tensor::cat(&[&vals, &Tensor::full(-1f32, (rows, pad), dev)?], 1)?;
            at = at.map(|i| Tensor::cat(&[&i, &Tensor::zeros((rows, pad), DType::U32, dev)?], 1)).transpose()?;
        }
        let chunks = vals.reshape((rows * n, chunk))?.contiguous()?;
        let order = chunks.arg_sort_last_dim(false)?.narrow(1, 0, m)?.contiguous()?;
        vals = chunks.gather(&order, 1)?.reshape((rows, n * m))?.contiguous()?;
        let from = match at {
            Some(i) => i.reshape((rows * n, chunk))?.contiguous()?.gather(&order, 1)?,
            None => {
                let base: Vec<u32> = (0..rows * n).map(|i| ((i % n) * chunk) as u32).collect();
                order.broadcast_add(&Tensor::from_vec(base, (rows * n, 1), dev)?)?
            }
        };
        at = Some(from.reshape((rows, n * m))?.contiguous()?);
    }
    let order = vals.arg_sort_last_dim(false)?.narrow(1, 0, m)?.contiguous()?;
    let top = vals.gather(&order, 1)?;
    Ok((top, at.map(|i| i.gather(&order, 1)).transpose()?.unwrap_or(order)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn sp(t: f32, k: usize, p: f32, rep: f32) -> SampleParams {
        SampleParams { temperature: t, top_p: p, top_k: k, repetition_penalty: rep, max_new_tokens: 1, ignore_eos: false }
    }

    pub(super) fn devices() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut d = vec![Device::Cpu];
        #[cfg(feature = "cuda")]
        d.extend(Device::new_cuda(0).ok());
        #[cfg(feature = "metal")]
        d.extend(Device::new_metal(0).ok());
        d
    }

    /// A uniform value of exactly 1 (cuRAND's range includes it) or 0 may not
    /// decide the draw.
    #[test]
    fn noise_is_finite_at_both_ends_of_the_uniform_range() -> Result<()> {
        for dev in devices() {
            let g = gumbel(&Tensor::new(&[0f32, 1e-10, 0.5, 1.0 - f32::EPSILON / 2.0, 1.0], &dev)?)?.to_vec1::<f32>()?;
            assert!(g.iter().all(|v| v.is_finite()), "{dev:?}: {g:?}");
            assert!(g.windows(2).all(|w| w[0] <= w[1]), "{dev:?}: {g:?}");
        }
        Ok(())
    }

    /// One token holds all but ~1e-12 of the mass of a real-sized vocabulary,
    /// so no other may appear.
    #[test]
    fn improbable_tokens_are_not_drawn() -> Result<()> {
        const V: usize = 151_936;
        for dev in devices() {
            // The host needs seconds per step for this vocabulary.
            let steps = if dev.is_cpu() { 2 } else { 500 };
            let mut row = vec![0f32; V];
            row[77] = 40.0;
            let l = Tensor::from_vec(row.repeat(8), (8, V), &dev)?;
            for _ in 0..steps {
                let out = sample_rows(&l, &vec![sp(1.0, 0, 1.0, 1.0); 8], &vec![vec![]; 8])?;
                assert_eq!(out, vec![77; 8], "{dev:?}");
            }
        }
        Ok(())
    }

    /// Whole-vocabulary path: each row is cut by its own limits only.
    #[test]
    fn truncation_of_a_row_ignores_the_other_rows() -> Result<()> {
        let p: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1];
        let cases = [sp(1.0, 0, 1.0, 1.0), sp(1.0, 0, 0.6, 1.0), sp(1.0, 2, 1.0, 1.0), sp(1.0, 3, 0.5, 1.0), sp(1.0, 0, 0.0, 1.0)];
        let want = [
            vec![0.4, 0.3, 0.2, 0.1],
            vec![0.4, 0.3, 0.0, 0.0],
            vec![4.0 / 7.0, 3.0 / 7.0, 0.0, 0.0],
            vec![4.0 / 9.0, 3.0 / 9.0, 0.0, 0.0],
            vec![0.4, 0.0, 0.0, 0.0],
        ];
        for dev in devices() {
            let all = truncate(Tensor::from_vec(p.repeat(5), (5, 4), &dev)?, &cases.iter().collect::<Vec<_>>())?.to_vec2::<f32>()?;
            for (i, q) in cases.iter().enumerate() {
                let alone = truncate(Tensor::from_vec(p.clone(), (1, 4), &dev)?, &[q])?.to_vec2::<f32>()?;
                for (got, who) in [(&all[i], "together"), (&alone[0], "alone")] {
                    assert!(got.iter().zip(&want[i]).all(|(a, b)| (a - b).abs() < 1e-5), "{dev:?} case {i} {who}: {got:?}");
                }
            }
        }
        Ok(())
    }

    /// The same through `sample_rows`, where a flat distribution sends the
    /// top-p row past the candidate set and beside a plain row.
    #[test]
    fn a_plain_row_keeps_its_distribution_beside_truncated_ones() -> Result<()> {
        let row: Vec<f32> = [0.4f32, 0.3, 0.2, 0.1].iter().map(|p| p.ln()).collect();
        // 1024 equal tokens: 90% of the mass is not within 256 candidates.
        let wide: Vec<f32> = (0..1024).map(|i| row.get(i).copied().unwrap_or(-30.0)).collect();
        for dev in devices() {
            let n = 2000;
            let l = Tensor::from_vec([wide.clone(), vec![0.0; 1024]].concat(), (2, 1024), &dev)?;
            let mut seen = [0usize; 4];
            for _ in 0..n {
                let out = sample_rows(&l, &[sp(1.0, 0, 1.0, 1.0), sp(1.0, 0, 0.9, 1.0)], &[vec![], vec![]])?;
                seen[out[0] as usize] += 1;
            }
            for (s, p) in seen.iter().zip([0.4, 0.3, 0.2, 0.1]) {
                assert!((*s as f64 / n as f64 - p).abs() < 0.06, "{dev:?}: {seen:?}");
            }
        }
        Ok(())
    }

    /// The candidate path measures top-p against the whole distribution, not
    /// against the candidates' share of it, whatever its neighbours ask for.
    #[test]
    fn top_p_counts_the_mass_outside_the_candidates() -> Result<()> {
        // 0.3 + 0.3 and 254 candidates of 0.0001; 0.3746 lies outside them.
        let mut cand = vec![0.0001f32; TOP_M];
        cand[..2].fill(0.3);
        let q = sp(1.0, 0, 0.60095, 1.0);
        for dev in devices() {
            for other in [None, Some(sp(1.0, 5, 1.0, 1.0)), Some(sp(1.0, 0, 1.0, 1.0))] {
                let params: Vec<SampleParams> = std::iter::once(q.clone()).chain(other).collect();
                let t = Tensor::from_vec(cand.repeat(params.len()), (params.len(), TOP_M), &dev)?;
                let kept = truncate_candidates(&t, &params, 4000)?.to_vec2::<f32>()?;
                assert_eq!(kept[0].iter().filter(|&&v| v > 0.0).count(), 12, "{dev:?} beside {:?}", params.get(1));
            }
        }
        Ok(())
    }

    #[test]
    fn top_k_one_and_tiny_top_p_are_argmax() -> Result<()> {
        let l = Tensor::new(&[[0.1f32, 3.0, 0.5, 2.9], [5.0, 0.0, 0.0, 4.0]], &Device::Cpu)?;
        for _ in 0..50 {
            let out = sample_rows(&l, &[sp(1.0, 1, 1.0, 1.0), sp(2.0, 0, 0.01, 1.0)], &[vec![], vec![]])?;
            assert_eq!(out, vec![1, 0]);
        }
        Ok(())
    }

    #[test]
    fn top_k_restricts_support() -> Result<()> {
        let l = Tensor::new(&[[1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0]], &Device::Cpu)?;
        let l = (l + Tensor::new(&[[0.6f32, 0.5, 0.4, 0.0, 0.0, 0.0]], &Device::Cpu)?)?;
        for _ in 0..200 {
            let t = sample_rows(&l, &[sp(1.0, 3, 1.0, 1.0)], &[vec![]])?[0];
            assert!(t < 3, "drew {t} outside top-3");
        }
        Ok(())
    }

    #[test]
    fn top_p_keeps_smallest_prefix_reaching_mass() -> Result<()> {
        // probs ~ [0.5, 0.3, 0.2]: top_p 0.6 keeps {0, 1}, never 2.
        let l = Tensor::new(&[[0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()]], &Device::Cpu)?;
        let mut seen = [0usize; 3];
        for _ in 0..400 {
            seen[sample_rows(&l, &[sp(1.0, 0, 0.6, 1.0)], &[vec![]])?[0] as usize] += 1;
        }
        assert_eq!(seen[2], 0, "{seen:?}");
        assert!(seen[0] > 0 && seen[1] > 0, "{seen:?}");
        Ok(())
    }

    #[test]
    fn repetition_penalty_matches_cpu_rule() -> Result<()> {
        // Token 0 positive (divided), token 1 negative (multiplied).
        let l = Tensor::new(&[[2.0f32, -1.0, 1.5]], &Device::Cpu)?;
        let out = sample_rows(&l, &[sp(0.0, 0, 1.0, 2.0)], &[vec![0, 1, 0]])?;
        assert_eq!(out, vec![2]); // 2/2=1.0 < 1.5
        Ok(())
    }

    #[test]
    fn sampling_distribution_tracks_softmax() -> Result<()> {
        let l = Tensor::new(&[[0.0f32, 1.0f32.ln() + 1.0]], &Device::Cpu)?; // p1 = e/(1+e) ~ 0.73
        let n = 2000;
        let mut ones = 0;
        for _ in 0..n {
            ones += sample_rows(&l, &[sp(1.0, 0, 1.0, 1.0)], &[vec![]])?[0] as usize;
        }
        let f = ones as f64 / n as f64;
        assert!((f - 0.731).abs() < 0.05, "frequency {f}");
        Ok(())
    }
}

#[cfg(test)]
mod top_m_tests {
    use super::*;

    /// Against a full sort on the host: rows of one chunk and of several, on
    /// every device, as each has its own limit to the rows it can sort.
    #[test]
    fn chunked_top_m_is_exact() -> Result<()> {
        for dev in super::tests::devices() {
            for v in [300usize, 1024, 1025, 8192, 20_000, 151_936, 300_000] {
                let data: Vec<f32> = (0..2 * v).map(|i| (((i * 7919) % 1_000_003) as f32) / 1_000_003.0).collect();
                let p = Tensor::from_vec(data.clone(), (2, v), &dev)?;
                let (vals, idx) = top_m(&p, TOP_M)?;
                let vals: Vec<Vec<f32>> = vals.to_vec2()?;
                let idx: Vec<Vec<u32>> = idx.to_vec2()?;
                for r in 0..2 {
                    let mut row: Vec<f32> = data[r * v..(r + 1) * v].to_vec();
                    row.sort_by(|a, b| b.total_cmp(a));
                    assert!(vals[r] == row[..TOP_M], "{dev:?}, {v} wide: {:?}, not {:?}", &vals[r][..4], &row[..4]);
                    assert!(idx[r].iter().zip(&vals[r]).all(|(&i, x)| data[r * v + i as usize] == *x), "{dev:?}, {v} wide");
                }
            }
        }
        Ok(())
    }

    /// The limits a chat uses, on the vocabulary of a real model.
    #[test]
    fn top_k_draws_likely_tokens_from_a_real_vocabulary() -> Result<()> {
        const V: usize = 151_936;
        let q = SampleParams { temperature: 0.6, top_p: 0.95, top_k: 20, repetition_penalty: 1.0, max_new_tokens: 1, ignore_eos: false };
        let mut row = vec![0f32; V];
        row[77] = 40.0;
        row[150_000] = 40.0;
        for dev in super::tests::devices() {
            let l = Tensor::from_vec(row.repeat(2), (2, V), &dev)?;
            let mut seen = std::collections::BTreeSet::new();
            for _ in 0..20 {
                seen.extend(sample_rows(&l, &[q.clone(), q.clone()], &[vec![], vec![]])?);
            }
            assert_eq!(seen.into_iter().collect::<Vec<_>>(), [77, 150_000], "{dev:?}");
        }
        Ok(())
    }
}
