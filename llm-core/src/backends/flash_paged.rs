//! Fused, batched attention via `candle-flash-attn`'s `flash_attn_varlen_windowed`
//! kernel.
//!
//! Replaces `Operator::PagedAttention`'s per-sequence Rust loop in
//! `candle.rs` (narrow/matmul/softmax issued once per sequence per layer -
//! confirmed via `LLM_PROFILE_STEP=1` to be the dominant cost at
//! concurrency, see PROGRESS.md "Phase 3") with ONE fused CUDA kernel call
//! per layer covering the whole batch, the same structural approach vLLM's
//! own PagedAttention kernel uses.
//!
//! This reuses the EXACT SAME per-sequence KV-history cache
//! (`CandleBackend::kv_history_cache`) the existing per-sequence loop
//! already maintains incrementally (append-only, no re-gathering raw block
//! storage every step) - an earlier version of this module instead gathered
//! every touched physical block from `gpu_kv_cache` fresh on every single
//! call, which regressed badly at higher concurrency (real, measured: more
//! VRAM churn than the loop it replaced, plus `O(total blocks)` work
//! repeated every step instead of `O(new tokens)`). Batching the SAME
//! already-cached per-sequence histories into one fused call keeps this
//! path's memory/compute footprint equivalent to the loop it replaces,
//! while still collapsing N sequential kernel launches into one.
//!
//! F16/BF16 KV only - the kernel's own dtype constraint (confirmed by
//! reading candle-flash-attn 0.11.1's source: `cuda_fwd_t::<f16>`/`<bf16>`
//! are the only two dispatch arms). Quantized (Q8/Q4) KV stays on the
//! existing loop in `candle.rs`, selected via `is_eligible` below - a
//! deterministic function of KV dtype/device, decided once per layer
//! execution, never a "try and fall back on failure" path, per CLAUDE.md's
//! no-silent-fallback rule.

use anyhow::Result;
use candle_core::{Device, Tensor};

use crate::types::KvDtype;

/// Whether the fused attention path applies to this layer's KV
/// configuration. Independent of any particular request - purely a
/// function of how this backend is configured (device, KV dtype, head_dim),
/// so the choice is identical for every sequence/layer/step. `head_dim` is a
/// real, generic kernel constraint (confirmed from candle-flash-attn
/// 0.11.1's own source: `bail!` on `head_size_og > 512` or not a multiple of
/// 8) - checking it here means an incompatible future model/layer routes to
/// the existing loop instead of failing at the kernel call itself.
pub(crate) fn is_eligible(dtype: KvDtype, device: &Device, head_dim: usize) -> bool {
    // Temporary diagnostic escape hatch while verifying this path's
    // correctness against the pre-existing loop - not a permanent feature.
    // Cached (not re-read every layer/step): `std::env::var` is a real
    // syscall-adjacent cost paid on this backend's hottest path otherwise.
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| {
        !matches!(std::env::var("LLM_DISABLE_FLASH_PAGED").as_deref(), Err(_) | Ok("0") | Ok("false"))
    }) {
        return false;
    }
    matches!(device, Device::Cuda(_))
        && matches!(dtype, KvDtype::F16 | KvDtype::BF16)
        && head_dim > 0
        && head_dim <= 512
        && head_dim % 8 == 0
}

/// Inputs for one layer's fused attention call.
pub(crate) struct FlashPagedArgs<'a> {
    /// Rotated Q, shape `(1, total_q_tokens, n_heads_q, head_dim)`.
    pub q: &'a Tensor,
    pub head_dim: usize,
    /// `batch.cu_seqlens` - cumulative NEW-token boundaries this step.
    pub cu_seqlens: &'a [u32],
    /// Per-sequence `(k_hist_rep, v_hist_rep, total_len)`, same order as
    /// `cu_seqlens` - the SAME cached, already-repeated (GQA-expanded),
    /// already-transposed-to-`(n_heads, total_len, head_dim)` history
    /// tensors `CandleBackend::kv_history_cache` maintains for the existing
    /// per-sequence loop (see that loop's own doc comment in `candle.rs`
    /// for why this is cheap: append-only, not a from-scratch rebuild).
    pub per_seq_hist: &'a [(Tensor, Tensor, usize)],
    pub softmax_scale: f32,
    /// `Some(window_len)` for sliding-window layers, `None` for full causal.
    pub window_len: Option<usize>,
}

/// Run the fused attention kernel for one layer's full batch. Returns
/// `Ok(None)` when this layer/config isn't eligible (caller must use the
/// existing per-sequence loop instead - not an error, a routing decision).
/// Returns `Err` for a real failure once eligible, never a silent fallback
/// to the slower loop.
#[cfg(feature = "cuda")]
pub(crate) fn try_run(
    kv_dtype: KvDtype,
    device: &Device,
    args: &FlashPagedArgs,
) -> Result<Option<Tensor>> {
    if !is_eligible(kv_dtype, device, args.head_dim) {
        return Ok(None);
    }

    let mut k_parts = Vec::with_capacity(args.per_seq_hist.len());
    let mut v_parts = Vec::with_capacity(args.per_seq_hist.len());
    let mut seqlens_k_vec = Vec::with_capacity(args.per_seq_hist.len() + 1);
    seqlens_k_vec.push(0u32);
    let mut acc = 0u32;
    let mut max_seqlen_k = 0usize;
    for (k, v, total_len) in args.per_seq_hist {
        // `k`/`v` arrive as `(n_heads, total_len, head_dim)` (matching the
        // per-sequence loop's own `k_hist_rep`/`v_hist_rep` layout) - flash's
        // varlen kernel wants the token axis first: `(total_len, n_heads,
        // head_dim)`, packed back-to-back across sequences.
        k_parts.push(k.transpose(0, 1)?.contiguous()?);
        v_parts.push(v.transpose(0, 1)?.contiguous()?);
        acc += *total_len as u32;
        seqlens_k_vec.push(acc);
        max_seqlen_k = max_seqlen_k.max(*total_len);
    }
    let k_cat = Tensor::cat(&k_parts, 0)?;
    let v_cat = Tensor::cat(&v_parts, 0)?;
    let seqlens_k = Tensor::from_vec(seqlens_k_vec, args.per_seq_hist.len() + 1, device)?;

    let seqlens_q = Tensor::from_slice(args.cu_seqlens, args.cu_seqlens.len(), device)?;
    let max_seqlen_q = args
        .cu_seqlens
        .windows(2)
        .map(|w| (w[1] - w[0]) as usize)
        .max()
        .unwrap_or(0);

    let (window_size_left, window_size_right) = match args.window_len {
        Some(w) => (Some(w.saturating_sub(1)), Some(0)),
        None => (None, Some(0)),
    };

    // `k_cat`/`v_cat` are reliably F16/BF16 already (`is_eligible` requires
    // it, and `kv_history_cache` is only ever populated in `compute_dtype`).
    // `q`, by contrast, is this layer's own activation tensor, which some
    // architectures/code paths upcast to F32 for numerical-safety reasons
    // unrelated to KV storage - cast IT to match K/V, not the other way
    // around, so a wider Q dtype never silently widens the much larger K/V
    // tensors instead.
    let q = args.q.squeeze(0)?.contiguous()?;
    let target_dtype = k_cat.dtype();
    let q = if q.dtype() != target_dtype { q.to_dtype(target_dtype)? } else { q };

    let out = candle_flash_attn::flash_attn_varlen_windowed(
        &q,
        &k_cat,
        &v_cat,
        &seqlens_q,
        &seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        args.softmax_scale,
        window_size_left,
        window_size_right,
    )?;
    Ok(Some(out))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn try_run(
    _kv_dtype: KvDtype,
    _device: &Device,
    _args: &FlashPagedArgs,
) -> Result<Option<Tensor>> {
    // `candle-flash-attn` is an optional CUDA-only dependency (see
    // llm-core/Cargo.toml's `cuda` feature) - without it there is no
    // kernel to call, so this path is simply never eligible. Matches
    // `is_eligible`, which would already return false here since it
    // requires `Device::Cuda`.
    Ok(None)
}
