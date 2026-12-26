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

use crate::paged_compressed::{self, Bits, Center, Pages};
use crate::KvDtype;

/// Whether the fused attention path applies to this layer's KV
/// configuration. Independent of any particular request - purely a
/// function of how this backend is configured (device, KV dtype, head_dim),
/// so the choice is identical for every sequence/layer/step. `head_dim` is a
/// real, generic kernel constraint (confirmed from candle-flash-attn
/// 0.11.1's own source: `bail!` on `head_size_og > 512` or not a multiple of
/// 8) - checking it here means an incompatible future model/layer routes to
/// the existing loop instead of failing at the kernel call itself.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn is_eligible(dtype: KvDtype, device: &Device, head_dim: usize) -> bool {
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
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct FlashPagedArgs<'a> {
    /// Rotated Q, shape `(1, total_q_tokens, n_heads_q, head_dim)`.
    pub q: &'a Tensor,
    pub head_dim: usize,
    /// `batch.cu_seqlens` - cumulative NEW-token boundaries this step.
    pub cu_seqlens: &'a [u32],
    /// Per-sequence `(k, v, total_len)`, same order as `cu_seqlens`: the
    /// contiguous token-major `(total_len, n_kv_heads, head_dim)` history
    /// views kept by the backend's KV history cache (GQA is broadcast by
    /// the kernel, not expanded).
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
pub fn try_run(
    kv_dtype: KvDtype,
    device: &Device,
    args: &FlashPagedArgs,
) -> Result<Option<Tensor>> {
    let half = matches!(args.q.dtype(), candle_core::DType::F16 | candle_core::DType::BF16);
    if !half || !is_eligible(kv_dtype, device, args.head_dim) {
        return Ok(None);
    }

    let mut k_parts = Vec::with_capacity(args.per_seq_hist.len());
    let mut v_parts = Vec::with_capacity(args.per_seq_hist.len());
    let mut seqlens_k_vec = Vec::with_capacity(args.per_seq_hist.len() + 1);
    seqlens_k_vec.push(0u32);
    let mut acc = 0u32;
    let mut max_seqlen_k = 0usize;
    for (k, v, total_len) in args.per_seq_hist {
        // Token-major `(total_len, n_kv_heads, head_dim)` already, as the
        // varlen kernel wants; packed back-to-back across sequences.
        k_parts.push(k.clone());
        v_parts.push(v.clone());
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
pub fn try_run(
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

// ---------------------------------------------------------------------------
// True paged KV cache (vLLM-style): one preallocated pool per layer, new
// tokens scattered into their slots in place, attention reading the pool
// through the block table. No per-step history copies.
// ---------------------------------------------------------------------------

/// Tokens per KV page for the paged path (the paged flash kernel tiles K/V
/// in 32-token chunks, so pages must be a multiple of 32).
pub const PAGED_BLOCK_SIZE: usize = 32;

/// Per-step tables shared by every layer of one forward pass.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct PagedStep {
    /// `[total_new_tokens]` u32: destination slot (`block * PAGE + offset`).
    pub slots: Tensor,
    /// `[batch, max_blocks]` u32, zero-padded.
    pub block_table: Tensor,
    /// Cumulative new-token / total-token lengths, `[batch + 1]` u32.
    pub seqlens_q: Tensor,
    pub seqlens_k: Tensor,
    pub max_q: usize,
    pub max_k: usize,
    /// Largest physical block id referenced this step.
    pub max_block: usize,
    /// Prefill steps (`max_q > 1`) only: the distinct pages the batch reads
    /// (`[n]` u32) and the block table renumbered into that list. Compressed pools
    /// expand just these pages for the flash kernel.
    pub compact: Option<(Tensor, Tensor)>,
    /// `seqlens_q` scaled by a query-group size, for grouped-query packing
    /// (built on first use, then shared by every layer).
    pub packed_q: std::sync::Mutex<Vec<(usize, Tensor)>>,
}

impl PagedStep {
    /// Cumulative query rows with `g` rows per sequence (decode steps).
    #[cfg(feature = "cuda")]
    fn packed_seqlens_q(&self, g: usize) -> Result<Tensor> {
        let mut c = self.packed_q.lock().map_err(|_| anyhow::anyhow!("packed query lengths poisoned"))?;
        if let Some((_, t)) = c.iter().find(|(k, _)| *k == g) {
            return Ok(t.clone());
        }
        let n = self.seqlens_q.elem_count();
        let t = Tensor::from_vec((0..n as u32).map(|i| i * g as u32).collect(), n, self.seqlens_q.device())?;
        c.push((g, t.clone()));
        Ok(t)
    }

    /// The distinct pages a prefill step reads and its block table over them.
    #[cfg(feature = "cuda")]
    fn pages(&self) -> Result<(&Tensor, &Tensor)> {
        let (src, table) = self
            .compact
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("compressed paged KV: prefill step built without its page list"))?;
        Ok((src, table))
    }

    /// `seq_lens_before[i]`: tokens already cached for sequence `i`.
    pub fn build(
        cu_seqlens: &[u32],
        block_tables: &[Vec<u32>],
        seq_lens_before: &[usize],
        device: &Device,
    ) -> Result<Self> {
        let b = block_tables.len();
        let mut slots = Vec::with_capacity(*cu_seqlens.last().unwrap_or(&0) as usize);
        let mut cu_k = Vec::with_capacity(b + 1);
        cu_k.push(0u32);
        let (mut max_q, mut max_k, mut max_block, mut max_blocks) = (0usize, 0usize, 0usize, 1usize);
        for i in 0..b {
            let n = (cu_seqlens[i + 1] - cu_seqlens[i]) as usize;
            let before = seq_lens_before[i];
            for t in 0..n {
                let abs = before + t;
                let blk = *block_tables[i].get(abs / PAGED_BLOCK_SIZE).ok_or_else(|| {
                    anyhow::anyhow!("paged KV: token {abs} beyond sequence {i}'s block table ({} blocks)", block_tables[i].len())
                })? as usize;
                slots.push((blk * PAGED_BLOCK_SIZE + abs % PAGED_BLOCK_SIZE) as u32);
            }
            let total = before + n;
            cu_k.push(cu_k[i] + total as u32);
            max_q = max_q.max(n);
            max_k = max_k.max(total);
            let used = total.div_ceil(PAGED_BLOCK_SIZE);
            max_blocks = max_blocks.max(used);
            if let Some(m) = block_tables[i][..used.min(block_tables[i].len())].iter().max() {
                max_block = max_block.max(*m as usize);
            }
        }
        let mut table = vec![0u32; b * max_blocks];
        for (i, bt) in block_tables.iter().enumerate() {
            for (j, &blk) in bt.iter().take(max_blocks).enumerate() {
                table[i * max_blocks + j] = blk;
            }
        }
        let compact = if max_q > 1 {
            let mut index: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            let mut src = Vec::new();
            let mut ctable = vec![0u32; b * max_blocks];
            for i in 0..b {
                let total = (cu_k[i + 1] - cu_k[i]) as usize;
                let used = total.div_ceil(PAGED_BLOCK_SIZE).min(block_tables[i].len());
                for (j, &blk) in block_tables[i][..used].iter().enumerate() {
                    let id = *index.entry(blk).or_insert_with(|| {
                        src.push(blk);
                        (src.len() - 1) as u32
                    });
                    ctable[i * max_blocks + j] = id;
                }
            }
            if src.is_empty() {
                src.push(0);
            }
            let n = src.len();
            Some((Tensor::from_vec(src, n, device)?, Tensor::from_vec(ctable, (b, max_blocks), device)?))
        } else {
            None
        };
        Ok(Self {
            slots: Tensor::from_vec(slots.clone(), slots.len(), device)?,
            block_table: Tensor::from_vec(table, (b, max_blocks), device)?,
            seqlens_q: Tensor::from_slice(cu_seqlens, cu_seqlens.len(), device)?,
            seqlens_k: Tensor::from_vec(cu_k, b + 1, device)?,
            max_q,
            max_k,
            max_block,
            compact,
            packed_q: Default::default(),
        })
    }
}

/// One paged-attention call for the whole batch. `q`: `[tokens, heads, hd]`.
#[cfg(feature = "cuda")]
pub fn paged_attention(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    step: &PagedStep,
    softmax_scale: f32,
    window_len: Option<usize>,
) -> Result<Tensor> {
    paged_attention_table(q, k_pool, v_pool, step, &step.block_table, softmax_scale, window_len)
}

#[cfg(feature = "cuda")]
fn paged_attention_table(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    step: &PagedStep,
    block_table: &Tensor,
    softmax_scale: f32,
    window_len: Option<usize>,
) -> Result<Tensor> {
    let q = q.to_dtype(k_pool.dtype())?.contiguous()?;
    let (tokens, heads, hd) = q.dims3()?;
    let (_, _, n_kv, _) = k_pool.dims4()?;
    // One new token per sequence and nothing masked: the `g` query heads that
    // share a KV head become `g` query rows of that head, so its keys and
    // values are read once instead of `g` times. Same math, exact.
    let unmasked = step.max_q == 1 && window_len.is_none_or(|w| step.max_k <= w);
    if unmasked && heads > n_kv && heads % n_kv == 0 {
        let g = heads / n_kv;
        let rows = crate::fused_step::swap_heads(&q.reshape((tokens, n_kv, g, hd))?)?.reshape((tokens * g, n_kv, hd))?;
        let out = candle_flash_attn::flash_attn_varlen_paged_windowed(
            &rows,
            k_pool,
            v_pool,
            &step.packed_seqlens_q(g)?,
            &step.seqlens_k,
            block_table,
            None,
            g,
            step.max_k,
            softmax_scale,
            None,
            None,
            PAGED_BLOCK_SIZE,
            None,
        )?;
        return Ok(crate::fused_step::swap_heads(&out.reshape((tokens, g, n_kv, hd))?)?.reshape((tokens, heads, hd))?);
    }
    let left = window_len.map(|w| w.saturating_sub(1));
    Ok(candle_flash_attn::flash_attn_varlen_paged_windowed(
        &q,
        k_pool,
        v_pool,
        &step.seqlens_q,
        &step.seqlens_k,
        block_table,
        None,
        step.max_q,
        step.max_k,
        softmax_scale,
        left,
        Some(0),
        PAGED_BLOCK_SIZE,
        None,
    )?)
}

#[cfg(not(feature = "cuda"))]
pub fn paged_attention(
    _q: &Tensor,
    _k_pool: &Tensor,
    _v_pool: &Tensor,
    _step: &PagedStep,
    _softmax_scale: f32,
    _window_len: Option<usize>,
) -> Result<Tensor> {
    Err(anyhow::anyhow!("paged KV attention requires the `cuda` feature"))
}

/// How a layer's paged K/V is stored.
#[derive(Clone)]
enum PageStore {
    /// Activation-dtype pages `[blocks, PAGE, n_kv, head_dim]`.
    Plain { k: Tensor, v: Tensor },
    /// 8- or 4-bit pages and the rotation they are stored in.
    Compressed { k: Pages, v: Pages, rot: Tensor },
}

/// One layer's paged K/V storage.
#[derive(Clone)]
pub struct PagedPool {
    store: PageStore,
    blocks: usize,
    /// Activation dtype attention runs in (F16/BF16).
    act_dtype: candle_core::DType,
}

/// Bytes one `(token, kv head)` row of K or V takes in paged storage.
pub fn page_row_bytes(dtype: KvDtype, head_dim: usize) -> usize {
    match dtype {
        KvDtype::F16 | KvDtype::BF16 => 2 * head_dim,
        KvDtype::Q8 => Bits::Eight.row_bytes(head_dim),
        KvDtype::Q4 => Bits::Four.row_bytes(head_dim),
    }
}

/// Most bytes of expanded keys and values a prefill step holds at once.
#[cfg(feature = "cuda")]
const MOST_EXPANDED: usize = 256 << 20;

impl PagedPool {
    pub fn zeros(blocks: usize, n_kv: usize, head_dim: usize, act_dtype: candle_core::DType, dtype: KvDtype, device: &Device) -> Result<Self> {
        let pages = |dt| Tensor::zeros((blocks, PAGED_BLOCK_SIZE, n_kv, head_dim), dt, device);
        let compressed = |bits| -> Result<PageStore> {
            let pages = || Pages::zeros(blocks, PAGED_BLOCK_SIZE, n_kv, head_dim, bits, device);
            Ok(PageStore::Compressed { k: pages()?, v: pages()?, rot: paged_compressed::rotation_tensor(head_dim, device)? })
        };
        let store = match dtype {
            KvDtype::F16 | KvDtype::BF16 => PageStore::Plain { k: pages(act_dtype)?, v: pages(act_dtype)? },
            KvDtype::Q8 => compressed(Bits::Eight)?,
            KvDtype::Q4 => compressed(Bits::Four)?,
        };
        Ok(Self { store, blocks, act_dtype })
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Copy every page of `old` (smaller, same layout) into the front of `self`.
    pub fn copy_from(&self, old: &PagedPool) -> Result<()> {
        match (&self.store, &old.store) {
            (PageStore::Plain { k, v }, PageStore::Plain { k: ok, v: ov }) => {
                k.slice_set(ok, 0, 0)?;
                v.slice_set(ov, 0, 0)?;
            }
            (PageStore::Compressed { k, v, .. }, PageStore::Compressed { k: ok, v: ov, .. }) => {
                k.copy_from(ok)?;
                v.copy_from(ov)?;
            }
            _ => anyhow::bail!("paged KV: cannot copy pages between storage formats"),
        }
        Ok(())
    }

    /// Store this step's new K/V rows (`[tokens, n_kv * head_dim]`).
    /// `center`: the offset compressed keys are stored without; plain pages
    /// hold keys whole and ignore it.
    pub fn write(&self, slots: &Tensor, k_rows: &Tensor, v_rows: &Tensor, center: Option<&Center>) -> Result<()> {
        match &self.store {
            PageStore::Plain { k, v } => crate::fused_step::kv_write(k, v, slots, k_rows, v_rows),
            PageStore::Compressed { k, v, rot } => {
                paged_compressed::write(k, slots, &k_rows.to_dtype(self.act_dtype)?, rot, center)?;
                paged_compressed::write(v, slots, &v_rows.to_dtype(self.act_dtype)?, rot, None)
            }
        }
    }

    /// Attention for the whole batch. `q`: `[tokens, heads, hd]`; `center` as
    /// given to [`Self::write`].
    pub fn attention(
        &self,
        q: &Tensor,
        step: &PagedStep,
        softmax_scale: f32,
        window_len: Option<usize>,
        center: Option<&Center>,
    ) -> Result<Tensor> {
        let left = window_len.map(|w| w.saturating_sub(1));
        let decode = step.max_q <= 1;
        match &self.store {
            PageStore::Plain { k, v } => paged_attention(q, k, v, step, softmax_scale, window_len),
            PageStore::Compressed { k, v, rot } if decode => {
                let q = q.to_dtype(self.act_dtype)?;
                paged_compressed::decode(&q, k, v, &step.block_table, &step.seqlens_k, rot, center, softmax_scale, left)
            }
            #[cfg(feature = "cuda")]
            PageStore::Compressed { k, v, rot } => {
                let (src, table) = step.pages()?;
                let (n_kv, hd, heads) = (k.n_kv()?, k.head_dim(), q.dim(1)?);
                let per_kv = heads / n_kv;
                // A long context is expanded a few KV heads at a time: heads
                // are independent, and all of them at once could take more
                // memory than the compressed cache itself.
                let head_bytes = src.elem_count() * PAGED_BLOCK_SIZE * hd * 2 * self.act_dtype.size_in_bytes();
                let at_once = (MOST_EXPANDED / head_bytes.max(1)).clamp(1, n_kv);
                let mut parts = Vec::with_capacity(n_kv.div_ceil(at_once));
                for h in (0..n_kv).step_by(at_once) {
                    let some = h..(h + at_once).min(n_kv);
                    let q = q.narrow(1, h * per_kv, some.len() * per_kv)?;
                    let k = paged_compressed::expand(k, src, some.clone(), self.act_dtype, rot, center)?;
                    let v = paged_compressed::expand(v, src, some, self.act_dtype, rot, None)?;
                    parts.push(paged_attention_table(&q, &k, &v, step, table, softmax_scale, window_len)?);
                }
                Ok(if parts.len() == 1 { parts.remove(0) } else { Tensor::cat(&parts, 1)? })
            }
            #[cfg(not(feature = "cuda"))]
            _ => Err(anyhow::anyhow!("compressed paged KV requires the `cuda` feature")),
        }
    }
}

/// Whether the paged KV path applies: CUDA build, CUDA device,
/// every layer's head_dim supported by the kernel. Decided once at load.
pub fn paged_eligible(dtype: KvDtype, device: &Device, head_dims: impl IntoIterator<Item = usize>) -> bool {
    if !cfg!(feature = "cuda") || !matches!(device, Device::Cuda(_)) {
        return false;
    }
    // Compressed pages need the NVRTC kernels in `paged_compressed`.
    if matches!(dtype, KvDtype::Q8 | KvDtype::Q4) && !crate::fused_delta::nvrtc_available() {
        return false;
    }
    if matches!(std::env::var("LLM_PAGED_KV").as_deref(), Ok("0") | Ok("false")) {
        return false;
    }
    head_dims.into_iter().all(|h| h > 0 && h <= 512 && h % 8 == 0)
}

/// `softmax(scale * q k^T) v` of `[batch, tokens, heads, head_dim]` tensors
/// (as linear layers leave them) with no mask: every token attends to all of its row, as in image and audio
/// encoders. On CUDA the fused kernel never writes out the tokens x tokens
/// scores, whose memory traffic otherwise dominates an image encoder.
pub fn full_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let hd = q.dim(3)?;
        let dt = q.dtype();
        let half = matches!(dt, candle_core::DType::F16 | candle_core::DType::BF16);
        if matches!(q.device(), Device::Cuda(_)) && half && hd > 0 && hd <= 512 && hd % 8 == 0 {
            return Ok(candle_flash_attn::flash_attn(&q.contiguous()?, &k.contiguous()?, &v.contiguous()?, scale as f32, false)?);
        }
    }
    let (b, tokens, heads, _) = q.dims4()?;
    let q = q.transpose(1, 2)?;
    let (kt, v) = (k.permute((0, 2, 3, 1))?.contiguous()?, v.transpose(1, 2)?.contiguous()?);
    // Queries are independent of each other: take only as many at a time as
    // keep the scores of a large image from filling memory.
    const MOST_SCORES: usize = 64 << 20;
    let step = (MOST_SCORES / (b * heads * k.dim(1)?).max(1)).clamp(1, tokens.max(1));
    let parts = (0..tokens)
        .step_by(step)
        .map(|at| {
            let q = q.narrow(2, at, step.min(tokens - at))?.contiguous()?;
            candle_nn::ops::softmax(&(q.matmul(&kt)? * scale)?, candle_core::D::Minus1)?.matmul(&v)
        })
        .collect::<candle_core::Result<Vec<_>>>()?;
    let out = if parts.len() == 1 { parts[0].clone() } else { Tensor::cat(&parts, 2)? };
    Ok(out.transpose(1, 2)?.contiguous()?)
}

#[cfg(all(test, feature = "cuda"))]
mod packed_tests {
    use super::*;
    use candle_core::{DType, D};

    /// Grouped-query packing against attention computed directly in F32, for
    /// sequences of different lengths, plus a sliding window that is active
    /// (never packed) and one that is not.
    #[test]
    fn packed_decode_matches_direct_attention() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        let (hd, lens) = (64usize, [1usize, 31, 33, 90]);
        let b = lens.len();
        for (heads, n_kv) in [(14usize, 2usize), (8, 1), (4, 4)] {
            let blocks = b * 3;
            let k = Tensor::randn(0f32, 1.0, (blocks, PAGED_BLOCK_SIZE, n_kv, hd), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0f32, 1.0, (blocks, PAGED_BLOCK_SIZE, n_kv, hd), &dev)?.to_dtype(DType::BF16)?;
            let q = Tensor::randn(0f32, 1.0, (b, heads, hd), &dev)?.to_dtype(DType::BF16)?;
            // Pages of one sequence are not adjacent.
            let tables: Vec<Vec<u32>> = (0..b).map(|i| (0..3).map(|j| (j * b + i) as u32).collect()).collect();
            let cu: Vec<u32> = (0..=b as u32).collect();
            let before: Vec<usize> = lens.iter().map(|l| l - 1).collect();
            let step = PagedStep::build(&cu, &tables, &before, &dev)?;
            let scale = 1.0 / (hd as f32).sqrt();
            for window in [None, Some(4096), Some(16)] {
                let out = paged_attention(&q, &k, &v, &step, scale, window)?.to_dtype(DType::F32)?;
                for (i, &len) in lens.iter().enumerate() {
                    let hist = |p: &Tensor| -> Result<Tensor> {
                        let idx = Tensor::from_slice(&tables[i], 3, &dev)?;
                        let t = p.index_select(&idx, 0)?.reshape((3 * PAGED_BLOCK_SIZE, n_kv, hd))?;
                        let keep = window.map_or(len, |w| len.min(w));
                        Ok(t.narrow(0, len - keep, keep)?.to_dtype(DType::F32)?.transpose(0, 1)?.contiguous()?)
                    };
                    let g = heads / n_kv;
                    let qi = q.narrow(0, i, 1)?.to_dtype(DType::F32)?.reshape((n_kv, g, hd))?;
                    let (ki, vi) = (hist(&k)?, hist(&v)?);
                    let w = candle_nn::ops::softmax(&(qi.matmul(&ki.t()?)? * scale as f64)?, D::Minus1)?;
                    let want = w.matmul(&vi)?.reshape((heads, hd))?;
                    let err = (out.narrow(0, i, 1)?.reshape((heads, hd))? - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert!(err < 0.03, "heads {heads}/{n_kv} len {len} window {window:?}: error {err}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn full_attention_matches_plain_math() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        // 72 is not a kernel size of its own (SigLIP's head).
        for hd in [64usize, 72] {
            let t = || Tensor::randn(0f32, 1.0, (1, 300, 4, hd), &dev);
            let (q, k, v) = (t()?, t()?, t()?);
            let scale = 1.0 / (hd as f64).sqrt();
            let want = full_attention(&q, &k, &v, scale)?;
            let h = |t: &Tensor| t.to_dtype(DType::F16);
            let got = full_attention(&h(&q)?, &h(&k)?, &h(&v)?, scale)?.to_dtype(DType::F32)?;
            let err = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(err < 0.01, "head {hd}: error {err}");
        }
        Ok(())
    }
}
