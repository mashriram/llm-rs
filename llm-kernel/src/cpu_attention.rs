//! Host (CPU) causal attention over a token-major K/V history, GQA-aware.
//!
//! Reads `k`/`v` as `[total, n_kv, d]` directly: no `repeat_kv` expansion,
//! no transpose, no history copy. One work item is a `(query token, kv
//! head)` pair covering the `n_rep` query heads that share that kv head, so
//! each K/V row is read once per group. Runs on candle's CPU worker pool
//! (the same one its matmuls use; a second pool would contend with it).

use anyhow::{anyhow, Result};

/// Shapes and masking for one sequence's attention call.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    /// New (query) tokens; they are the last `q_len` positions of `total`.
    pub q_len: usize,
    /// History length including the new tokens.
    pub total: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub scale: f32,
    /// Sliding window: query at position `p` sees keys `p + 1 - w ..= p`.
    pub window: Option<usize>,
}

/// `q`: `[q_len, n_heads, d]`, `k`/`v`: `[total, n_kv, d]` (row-major).
/// Returns `[q_len, n_heads * d]`.
pub fn attend(q: &[f32], k: &[f32], v: &[f32], s: AttnShape) -> Result<Vec<f32>> {
    let AttnShape { q_len, total, n_heads, n_kv, head_dim: d, scale, window } = s;
    if n_kv == 0 || n_heads % n_kv != 0 || q_len > total {
        return Err(anyhow!("cpu attention: bad shape {s:?}"));
    }
    if q.len() != q_len * n_heads * d || k.len() < total * n_kv * d || v.len() < total * n_kv * d {
        return Err(anyhow!(
            "cpu attention: buffer sizes q={} k={} v={} do not match {s:?}",
            q.len(),
            k.len(),
            v.len()
        ));
    }
    let n_rep = n_heads / n_kv;
    let mut out = vec![0f32; q_len * n_heads * d];
    struct OutPtr(*mut f32);
    // SAFETY: each work item (i, g) writes only out[i, g*n_rep..(g+1)*n_rep, :],
    // disjoint across items; `out` outlives `execute_chunked`, which returns
    // only after every worker finished.
    unsafe impl Sync for OutPtr {}
    let optr = OutPtr(out.as_mut_ptr());
    let optr = &optr;
    let first_pos = total - q_len;
    candle_core::utils::barrier_pool().execute_chunked(q_len * n_kv, |range| {
        let mut scores = vec![0f32; total];
        let mut acc = vec![0f32; d];
        for item in range {
            let (i, g) = (item / n_kv, item % n_kv);
            let pos = first_pos + i;
            let lo = window.map_or(0, |w| (pos + 1).saturating_sub(w));
            let keys = lo..pos + 1;
            for hr in 0..n_rep {
                let h = g * n_rep + hr;
                let qh = &q[(i * n_heads + h) * d..][..d];
                let mut max = f32::NEG_INFINITY;
                for j in keys.clone() {
                    let sc = dot(qh, &k[(j * n_kv + g) * d..][..d]) * scale;
                    scores[j] = sc;
                    max = max.max(sc);
                }
                let mut sum = 0f32;
                for j in keys.clone() {
                    let e = (scores[j] - max).exp();
                    scores[j] = e;
                    sum += e;
                }
                acc.fill(0.0);
                for j in keys.clone() {
                    axpy(&mut acc, scores[j], &v[(j * n_kv + g) * d..][..d]);
                }
                let inv = 1.0 / sum;
                let o = (i * n_heads + h) * d;
                for (e, a) in acc.iter().enumerate() {
                    // SAFETY: o + e < q_len*n_heads*d = out.len(); only this
                    // item writes head h of token i (see OutPtr).
                    unsafe { *optr.0.add(o + e) = a * inv };
                }
            }
        }
    });
    Ok(out)
}

/// 8 independent accumulators so the loop vectorizes without fast-math.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (ac, ar) = a.split_at(a.len() / 8 * 8);
    let (bc, br) = b.split_at(ac.len());
    for (x, y) in ac.chunks_exact(8).zip(bc.chunks_exact(8)) {
        for l in 0..8 {
            s[l] += x[l] * y[l];
        }
    }
    let tail: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    s.iter().sum::<f32>() + tail
}

#[inline]
fn axpy(acc: &mut [f32], a: f32, x: &[f32]) {
    for (o, v) in acc.iter_mut().zip(x) {
        *o += a * v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive reference: expand kv heads, full softmax with explicit mask.
    fn reference(q: &[f32], k: &[f32], v: &[f32], s: AttnShape) -> Vec<f32> {
        let d = s.head_dim;
        let n_rep = s.n_heads / s.n_kv;
        let mut out = vec![0f32; s.q_len * s.n_heads * d];
        for i in 0..s.q_len {
            let pos = s.total - s.q_len + i;
            for h in 0..s.n_heads {
                let g = h / n_rep;
                let visible = |j: usize| j <= pos && s.window.is_none_or(|w| j + w > pos);
                let sc: Vec<f64> = (0..s.total)
                    .map(|j| {
                        if !visible(j) {
                            return f64::NEG_INFINITY;
                        }
                        (0..d).map(|e| (q[(i * s.n_heads + h) * d + e] * k[(j * s.n_kv + g) * d + e]) as f64).sum::<f64>()
                            * s.scale as f64
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for e in 0..d {
                    let o: f64 = (0..s.total).map(|j| ex[j] * v[(j * s.n_kv + g) * d + e] as f64).sum();
                    out[(i * s.n_heads + h) * d + e] = (o / z) as f32;
                }
            }
        }
        out
    }

    fn rand(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(2654435761) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn matches_reference_for_decode_prefill_gqa_and_window() {
        for (q_len, total, n_heads, n_kv, d, window) in [
            (1, 37, 8, 2, 64, None),
            (5, 5, 4, 4, 32, None),
            (7, 20, 6, 1, 72, None),
            (3, 50, 8, 2, 128, Some(16)),
            (1, 9, 2, 2, 40, Some(4)),
        ] {
            let s = AttnShape { q_len, total, n_heads, n_kv, head_dim: d, scale: 1.0 / (d as f32).sqrt(), window };
            let q = rand(q_len * n_heads * d, 1);
            let k = rand(total * n_kv * d, 2);
            let v = rand(total * n_kv * d, 3);
            let got = attend(&q, &k, &v, s).unwrap();
            let want = reference(&q, &k, &v, s);
            let diff = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            assert!(diff < 1e-5, "{s:?}: max diff {diff}");
        }
    }

    #[test]
    fn rejects_mismatched_buffers() {
        let s = AttnShape { q_len: 1, total: 4, n_heads: 2, n_kv: 1, head_dim: 8, scale: 1.0, window: None };
        assert!(attend(&[0.0; 15], &[0.0; 32], &[0.0; 32], s).is_err());
    }
}
