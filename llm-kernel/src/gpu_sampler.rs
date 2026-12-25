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

    // Rows that are greedy after the penalty (temperature ~ 0) are argmax.
    let temps: Vec<f32> = params.iter().map(|p| if p.temperature <= 1e-5 { 1.0 } else { p.temperature }).collect();
    let greedy: Vec<bool> = params.iter().map(|p| p.temperature <= 1e-5).collect();
    let argmax: Vec<u32> = l.argmax(D::Minus1)?.to_dtype(DType::U32)?.to_vec1()?;
    if greedy.iter().all(|&g| g) {
        return Ok(argmax);
    }

    // NaN logits count as zero probability (same as the CPU sampler).
    let l = l.ne(&l)?.where_cond(&Tensor::full(f32::NEG_INFINITY, (rows, vocab), &dev)?, &l)?;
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
        // Rank masks on the candidate set (exact CPU-sampler semantics).
        let ranks = Tensor::arange(0u32, m as u32, &dev)?.to_dtype(DType::F32)?.unsqueeze(0)?;
        let ks: Vec<f32> = params.iter().map(|q| if q.top_k > 0 && q.top_k < vocab { q.top_k as f32 } else { m as f32 }).collect();
        let k = Tensor::from_vec(ks, (rows, 1), &dev)?;
        let mut cp = (cand_p.clone() * ranks.broadcast_lt(&k)?.to_dtype(DType::F32)?)?;
        cp = cp.broadcast_div(&cp.sum_keepdim(1)?)?; // top-k renormalization
        let tps: Vec<f32> = params.iter().map(|q| if q.top_p < 1.0 { q.top_p.max(0.0) } else { 2.0 }).collect();
        let tp = Tensor::from_vec(tps, (rows, 1), &dev)?;
        // Keep token i iff the mass strictly before it is < top_p.
        let before = (cp.cumsum(1)? - &cp)?;
        cp = (&cp * before.broadcast_lt(&tp)?.to_dtype(DType::F32)?)?;
        let u = Tensor::rand(1e-10f32, 1.0f32, (rows, m), &dev)?;
        let g = u.log()?.neg()?.log()?.neg()?;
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
        let mut fp = p.index_select(&idx, 0)?;
        let fparams: Vec<&SampleParams> = full_rows.iter().map(|&r| &params[r]).collect();
        let n = full_rows.len();
        if fparams.iter().any(|q| q.top_k > 0 && q.top_k < vocab) {
            let ks: Vec<f32> = fparams.iter().map(|q| if q.top_k > 0 && q.top_k < vocab { q.top_k as f32 } else { 0.0 }).collect();
            let tk = bisect_threshold(&fp, &Tensor::from_vec(ks, (n, 1), &dev)?, false)?;
            fp = (&fp * fp.broadcast_ge(&tk)?.to_dtype(DType::F32)?)?;
            fp = fp.broadcast_div(&fp.sum_keepdim(1)?)?;
        }
        if fparams.iter().any(|q| q.top_p < 1.0) {
            let ps: Vec<f32> = fparams.iter().map(|q| if q.top_p < 1.0 { q.top_p.max(0.0) } else { 0.0 }).collect();
            let tpv = bisect_threshold(&fp, &Tensor::from_vec(ps, (n, 1), &dev)?, true)?;
            fp = (&fp * fp.broadcast_ge(&tpv)?.to_dtype(DType::F32)?)?;
        }
        let u = Tensor::rand(1e-10f32, 1.0f32, (n, vocab), &dev)?;
        let g = u.log()?.neg()?.log()?.neg()?;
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

/// Exact global top-`m` per row via chunked sorts: every chunk's top-`m`
/// survives stage 1, so the union contains the row's true top-`m`.
/// Returns (values desc `[rows, m]`, global indices `[rows, m]` u32).
fn top_m(p: &Tensor, m: usize) -> Result<(Tensor, Tensor)> {
    let (rows, vocab) = p.dims2()?;
    let dev = p.device().clone();
    let chunk = CHUNK.min(vocab.next_power_of_two());
    let nchunks = vocab.div_ceil(chunk);
    let padded = nchunks * chunk;
    let p = if padded > vocab {
        // Probabilities are >= 0, so -1 padding always sorts last.
        Tensor::cat(&[p, &Tensor::full(-1f32, (rows, padded - vocab), &dev)?], 1)?
    } else {
        p.clone()
    };
    let per = m.min(chunk);
    let chunks = p.reshape((rows * nchunks, chunk))?.contiguous()?;
    let order = chunks.arg_sort_last_dim(false)?.narrow(1, 0, per)?.contiguous()?;
    let vals = chunks.gather(&order, 1)?.reshape((rows, nchunks * per))?;
    let base: Vec<u32> = (0..rows * nchunks).map(|i| ((i % nchunks) * chunk) as u32).collect();
    let base = Tensor::from_vec(base, (rows * nchunks, 1), &dev)?;
    let gidx = order.broadcast_add(&base)?.reshape((rows, nchunks * per))?;
    let order2 = vals.contiguous()?.arg_sort_last_dim(false)?.narrow(1, 0, m)?.contiguous()?;
    let top_v = vals.contiguous()?.gather(&order2, 1)?;
    let top_i = gidx.contiguous()?.gather(&order2, 1)?;
    Ok((top_v, top_i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn sp(t: f32, k: usize, p: f32, rep: f32) -> SampleParams {
        SampleParams { temperature: t, top_p: p, top_k: k, repetition_penalty: rep, max_new_tokens: 1, ignore_eos: false }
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
    use candle_core::Device;

    #[test]
    fn chunked_top_m_is_exact() -> Result<()> {
        // 20_000-wide rows force several chunks; compare to a full CPU sort.
        let v = 20_000usize;
        let data: Vec<f32> = (0..2 * v).map(|i| (((i * 7919) % 10007) as f32) / 10007.0).collect();
        let p = Tensor::from_vec(data.clone(), (2, v), &Device::Cpu)?;
        let (vals, idx) = top_m(&p, 64)?;
        let vals: Vec<Vec<f32>> = vals.to_vec2()?;
        let idx: Vec<Vec<u32>> = idx.to_vec2()?;
        for r in 0..2 {
            let mut row: Vec<f32> = data[r * v..(r + 1) * v].to_vec();
            row.sort_by(|a, b| b.partial_cmp(a).unwrap());
            assert_eq!(vals[r], row[..64].to_vec());
            for (k, &i) in idx[r].iter().enumerate() {
                assert_eq!(data[r * v + i as usize], vals[r][k]);
            }
        }
        Ok(())
    }
}
