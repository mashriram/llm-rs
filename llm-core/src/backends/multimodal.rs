//! Multimodal (image/audio) embedding splicing.
//!
//! Encoded media embeddings replace placeholder-token runs in the packed
//! `[1, total_tokens, hidden]` prefill tensor. Each sequence's media are
//! matched only against THAT sequence's own token range (`cu_seqlens`), and
//! the k-th media item goes into the k-th run of identical token ids whose
//! length equals that item's embedding count. Anything that doesn't line up
//! is an error - never a silent pass-through that lets the model answer as
//! if no image had been attached.

use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};

/// Smallest embedding count we will try to locate by run-length. Below this a
/// "run of identical token ids" is too likely to be ordinary text.
const MIN_PLACEHOLDER_RUN: usize = 4;

/// Runs of identical consecutive token ids as `(start, len)`, in order.
fn runs(token_ids: &[u32]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < token_ids.len() {
        let mut j = i + 1;
        while j < token_ids.len() && token_ids[j] == token_ids[i] {
            j += 1;
        }
        out.push((i, j - i));
        i = j;
    }
    out
}

/// One sequence's media to splice: `(sequence index in the batch, embeddings
/// in prompt order)`, each embedding shaped `[1, n_tokens, >= hidden]`.
pub(crate) type SeqMedia = (usize, Vec<Tensor>);

/// Locate, for every embedding of every sequence, the absolute token offset of
/// its placeholder run. Pure index math (no tensors) so it is unit-testable.
pub(crate) fn locate_placeholders(
    token_ids: &[u32],
    cu_seqlens: &[u32],
    per_seq_lens: &[(usize, Vec<usize>)],
    kind: &str,
) -> Result<Vec<(usize, usize)>> {
    let mut spans = Vec::new();
    for (seq_idx, lens) in per_seq_lens {
        let (lo, hi) = match (cu_seqlens.get(*seq_idx), cu_seqlens.get(*seq_idx + 1)) {
            (Some(&lo), Some(&hi)) if lo <= hi && (hi as usize) <= token_ids.len() => {
                (lo as usize, hi as usize)
            }
            _ => return Err(anyhow!("{kind} splice: sequence index {seq_idx} out of range for cu_seqlens")),
        };
        let seq_runs = runs(&token_ids[lo..hi]);
        let mut cursor = 0usize; // index into seq_runs; matches are strictly in order
        for (k, &n) in lens.iter().enumerate() {
            if n < MIN_PLACEHOLDER_RUN {
                return Err(anyhow!(
                    "{kind} #{k} encoded to only {n} embeddings; cannot locate a placeholder run that short reliably"
                ));
            }
            let found = seq_runs[cursor..].iter().position(|&(_, len)| len == n);
            match found {
                Some(off) => {
                    let (start, _) = seq_runs[cursor + off];
                    spans.push((lo + start, n));
                    cursor += off + 1;
                }
                None => {
                    let longest = seq_runs.iter().map(|r| r.1).max().unwrap_or(0);
                    return Err(anyhow!(
                        "{kind} #{k} of sequence {seq_idx} produced {n} embeddings but the prompt has no \
                         matching run of {n} placeholder tokens (longest repeated-token run: {longest}). \
                         The prompt must contain exactly {n} copies of the model's {kind} placeholder token \
                         for each attached {kind}; refusing to answer as if no {kind} was attached"
                    ));
                }
            }
        }
    }
    Ok(spans)
}

/// Splice every sequence's media embeddings into `hidden` (`[1, total, D]`).
/// Embeddings wider than `D` are narrowed to the first `D` channels (DeepStack
/// encoders append extra per-layer features after the main embedding).
pub(crate) fn splice_media(
    hidden: &Tensor,
    token_ids: &[u32],
    cu_seqlens: &[u32],
    per_seq: &[SeqMedia],
    kind: &str,
    pre_divide: Option<f32>,
) -> Result<(Tensor, Vec<(usize, usize)>)> {
    if per_seq.is_empty() {
        return Ok((hidden.clone(), Vec::new()));
    }
    let (b, total, d) = hidden.dims3()?;
    if b != 1 || total != token_ids.len() {
        return Err(anyhow!(
            "{kind} splice expects the packed [1, total_tokens, D] layout (got [{b}, {total}, {d}] for {} tokens)",
            token_ids.len()
        ));
    }
    let lens: Vec<(usize, Vec<usize>)> = per_seq
        .iter()
        .map(|(i, es)| Ok((*i, es.iter().map(|e| e.dim(1)).collect::<candle_core::Result<Vec<_>>>()?)))
        .collect::<Result<_>>()?;
    let spans = locate_placeholders(token_ids, cu_seqlens, &lens, kind)?;
    let embeds: Vec<&Tensor> = per_seq.iter().flat_map(|(_, es)| es.iter()).collect();

    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&i| spans[i].0);
    let dtype: DType = hidden.dtype();
    let mut parts: Vec<Tensor> = Vec::with_capacity(order.len() * 2 + 1);
    let mut pos = 0usize;
    for i in order {
        let (start, n) = spans[i];
        if start < pos {
            return Err(anyhow!("{kind} splice: overlapping placeholder runs"));
        }
        if start > pos {
            parts.push(hidden.narrow(1, pos, start - pos)?);
        }
        let e = embeds[i];
        let ed = e.dim(2)?;
        if ed < d {
            return Err(anyhow!("{kind} embedding width {ed} is smaller than the model hidden size {d}"));
        }
        let e = if ed > d { e.narrow(2, 0, d)? } else { e.clone() };
        let e = e.to_dtype(dtype)?;
        let e = match pre_divide {
            Some(s) => (e / s as f64)?,
            None => e,
        };
        parts.push(e);
        pos = start + n;
    }
    if pos < total {
        parts.push(hidden.narrow(1, pos, total - pos)?);
    }
    Ok((Tensor::cat(&parts, 1)?, spans))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locates_runs_per_sequence_in_order() {
        // seq0: text + 4x image(9) ; seq1: text + 4x image(9) + text + 5x audio(7)
        let toks = [1, 2, 9, 9, 9, 9, 3, /* seq1 */ 4, 9, 9, 9, 9, 5, 7, 7, 7, 7, 7];
        let cu = [0, 7, 18];
        let spans = locate_placeholders(&toks, &cu, &[(0, vec![4]), (1, vec![4])], "image").unwrap();
        assert_eq!(spans, vec![(2, 4), (8, 4)]);
        let spans = locate_placeholders(&toks, &cu, &[(1, vec![5])], "audio").unwrap();
        assert_eq!(spans, vec![(13, 5)]);
    }

    #[test]
    fn missing_placeholder_is_an_error_not_a_noop() {
        let toks = [1, 2, 3, 4, 5, 6];
        let err = locate_placeholders(&toks, &[0, 6], &[(0, vec![4])], "image").unwrap_err();
        assert!(err.to_string().contains("no matching run"), "{err}");
    }

    #[test]
    fn two_images_go_to_two_runs_in_order() {
        let toks = [1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 9, 9];
        let spans = locate_placeholders(&toks, &[0, 12], &[(0, vec![4, 6])], "image").unwrap();
        assert_eq!(spans, vec![(1, 4), (6, 6)]);
    }

    #[test]
    fn splice_replaces_only_the_run() -> Result<()> {
        let dev = candle_core::Device::Cpu;
        let hidden = Tensor::zeros((1, 6, 2), DType::F32, &dev)?;
        let img = Tensor::ones((1, 4, 3), DType::F32, &dev)?; // wider than D: narrowed
        let (out, spans) = splice_media(&hidden, &[1, 9, 9, 9, 9, 2], &[0, 6], &[(0, vec![img])], "image", None)?;
        assert_eq!(spans, vec![(1, 4)]);
        let v: Vec<Vec<f32>> = out.squeeze(0)?.to_vec2()?;
        assert_eq!(v[0], vec![0.0, 0.0]);
        assert_eq!(v[1], vec![1.0, 1.0]);
        assert_eq!(v[4], vec![1.0, 1.0]);
        assert_eq!(v[5], vec![0.0, 0.0]);
        Ok(())
    }
}
