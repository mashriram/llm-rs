//! Model-agnostic, hardware-aware CUDA Graph capture & replay for decode steps.
//!
//! Why: a 24-to-40-layer transformer decode step launches 400–700 tiny CUDA kernels.
//! At 5–10 µs host launch overhead each, CPU launch latency dominates both single-
//! stream decode and high-concurrency batches. Capturing the decode forward pass
//! once per `(batch_size, max_blocks_bucket)` replays the entire transformer in
//! ONE `cuGraphLaunch` driver call.
//!
//! Model-agnosticism: eligibility is decided purely from the compiled `ComputeGraph`
//! operators and weight device placement (zero model-name checks). Any architecture
//! whose decode graph uses GPU-resident weights and capture-safe ops gets CUDA
//! graphs automatically; models with host-syncing ops (SSM/MoE/CPU-offloaded embeds)
//! transparently stay on the eager paged-KV path.
//!
//! Cross-hardware: compiled only with `--features cuda`; non-CUDA builds (Metal,
//! x86 AVX2/AVX-512, ARM64 NEON) compile a zero-cost stub.

#[cfg(feature = "cuda")]
use std::collections::HashMap;
use anyhow::Result;
use candle_core::{Device, Tensor};

use crate::backends::flash_paged::{PagedStep, PAGED_BLOCK_SIZE};
use crate::graph::ops::{ComputeGraph, Operator};

/// Whether CUDA Graphs are enabled via environment (`LLM_CUDA_GRAPH`, default: on).
pub(crate) fn is_enabled() -> bool {
    if !cfg!(feature = "cuda") {
        return false;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("LLM_CUDA_GRAPH").as_deref(),
            Ok("0") | Ok("false") | Ok("FALSE") | Ok("off")
        )
    })
}

/// Round `used_blocks` up to a power-of-2 bucket so one captured graph serves
/// all decode steps in that context-length range without recapturing.
pub(crate) fn max_blocks_bucket(used_blocks: usize) -> usize {
    used_blocks.max(4).next_power_of_two()
}

/// Purely structural check: returns `true` iff every operator in `graph` can be
/// safely captured inside a CUDA graph (no CPU-GPU syncs or host-side control flow).
///
/// Multimodal ops (`VisualEmbed`, `SpliceTensors`, `AudioEmbed`, `SpliceAudioTensors`,
/// `DeepStackFuse`) are included because `is_cuda_graph_step` only runs on pure text
/// decode steps where `batch.media` is empty, making all five zero-sync pass-throughs.
pub(crate) fn graph_ops_capture_safe(graph: &ComputeGraph) -> bool {
    !graph.ops.is_empty()
        && graph.ops.iter().all(|op| {
            matches!(
                op,
                Operator::Embed { .. }
                    | Operator::VisualEmbed { .. }
                    | Operator::SpliceTensors { .. }
                    | Operator::AudioEmbed { .. }
                    | Operator::SpliceAudioTensors { .. }
                    | Operator::DeepStackFuse { .. }
                    | Operator::RMSNorm { .. }
                    | Operator::LayerNorm { .. }
                    | Operator::MatMul { .. }
                    | Operator::ExtractQGate { .. }
                    | Operator::Rope { .. }
                    | Operator::RopeQ { .. }
                    | Operator::RopeSkip { .. }
                    | Operator::PagedAttention { .. }
                    | Operator::Activation { .. }
                    | Operator::Mul { .. }
                    | Operator::Add { .. }
                    | Operator::Sub { .. }
                    | Operator::Div { .. }
                    | Operator::Scale { .. }
                    | Operator::TensorScale { .. }
                    | Operator::Softcap { .. }
                    | Operator::Slice { .. }
                    | Operator::PleInput { .. }
                    | Operator::PleLayer { .. }
            )
        })
}

/// Host-prepared flat u32 buffers for one decode step (all sequences have 1 new token).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct DecodeStepHostInputs {
    pub batch_size: usize,
    pub max_blocks_cap: usize,
    pub max_block: usize,
    pub token_ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub slots: Vec<u32>,
    pub block_table: Vec<u32>,
    pub seqlens_k: Vec<u32>,
}

impl DecodeStepHostInputs {
    pub(crate) fn build(
        token_ids: &[u32],
        block_tables: &[Vec<crate::types::BlockId>],
        seq_lens_before: &[usize],
    ) -> Result<Self> {
        let b = block_tables.len();
        let mut positions = Vec::with_capacity(b);
        let mut slots = Vec::with_capacity(b);
        let mut seqlens_k = Vec::with_capacity(b + 1);
        seqlens_k.push(0u32);
        let mut max_blocks_used = 1usize;
        let mut max_block = 0usize;

        for i in 0..b {
            let before = seq_lens_before[i];
            positions.push(before as u32);
            let blk_idx = before / PAGED_BLOCK_SIZE;
            let blk = *block_tables[i].get(blk_idx).ok_or_else(|| {
                anyhow::anyhow!(
                    "cuda_graph decode: token {before} beyond sequence {i}'s block table ({} blocks)",
                    block_tables[i].len()
                )
            })? as usize;
            slots.push((blk * PAGED_BLOCK_SIZE + before % PAGED_BLOCK_SIZE) as u32);
            let total = before + 1;
            seqlens_k.push(seqlens_k[i] + total as u32);
            let used = total.div_ceil(PAGED_BLOCK_SIZE);
            max_blocks_used = max_blocks_used.max(used);
            if let Some(&m) = block_tables[i][..used.min(block_tables[i].len())].iter().max() {
                max_block = max_block.max(m as usize);
            }
        }

        let max_blocks_cap = max_blocks_bucket(max_blocks_used);
        let mut block_table = vec![0u32; b * max_blocks_cap];
        for (i, bt) in block_tables.iter().enumerate() {
            for (j, &blk) in bt.iter().take(max_blocks_cap).enumerate() {
                block_table[i * max_blocks_cap + j] = blk;
            }
        }

        Ok(Self {
            batch_size: b,
            max_blocks_cap,
            max_block,
            token_ids: token_ids.to_vec(),
            positions,
            slots,
            block_table,
            seqlens_k,
        })
    }
}

#[cfg(feature = "cuda")]
mod imp {
    use super::*;
    use anyhow::{anyhow, bail};
    use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaGraph, DevicePtr};
    use candle_core::Storage;

    /// `CudaGraph` is `!Send`/`!Sync` in `cudarc` because concurrent graph launches
    /// without external synchronization are unsafe. `CandleBackend` stores
    /// `DecodeGraphCache` behind a `parking_lot::Mutex` and only executes on the
    /// serialized engine thread, guaranteeing exclusive access.
    struct SendCudaGraph(CudaGraph);
    // SAFETY: All access to `SendCudaGraph` is serialized by `CandleBackend::decode_graphs` Mutex.
    unsafe impl Send for SendCudaGraph {}
    // SAFETY: All access to `SendCudaGraph` is serialized by `CandleBackend::decode_graphs` Mutex.
    unsafe impl Sync for SendCudaGraph {}

    /// Async H2D copy into an existing contiguous GPU `u32` tensor without reallocating
    /// (preserves the exact device address captured in the CUDA graph).
    fn copy_u32_inplace(dst: &Tensor, src: &[u32]) -> Result<()> {
        if dst.elem_count() != src.len() {
            bail!(
                "cuda_graph copy_u32_inplace: dst elem_count {} != src len {}",
                dst.elem_count(),
                src.len()
            );
        }
        if !dst.is_contiguous() {
            bail!("cuda_graph copy_u32_inplace: dst tensor is not contiguous");
        }
        let (storage, _) = dst.storage_and_layout();
        let Storage::Cuda(cs) = &*storage else {
            bail!("cuda_graph copy_u32_inplace: dst tensor is not on CUDA");
        };
        let slice = cs.as_cuda_slice::<u32>()?;
        let stream = cs.device.cuda_stream();
        let (ptr, _guard) = slice.device_ptr(&stream);
        // SAFETY: `ptr` is a valid contiguous device allocation of `dst.elem_count() == src.len()`
        // `u32` elements on `stream`, and `src` is a valid host slice of equal length.
        unsafe {
            result::memcpy_htod_async(ptr, src, stream.cu_stream())
                .map_err(|e| anyhow!("cuda_graph memcpy_htod_async failed: {e}"))?;
        }
        Ok(())
    }

    pub(crate) struct CapturedDecodeGraph {
        /// Declared FIRST so `cuGraphExecDestroy` runs BEFORE the captured tensors
        /// (`input_ids`, `positions`, `paged_step`, `logits_out`) are freed.
        graph: SendCudaGraph,
        pub input_ids: Tensor,
        pub positions: Tensor,
        pub paged_step: PagedStep,
        pub logits_out: Tensor,
        pub pool_gen: u64,
    }

    impl CapturedDecodeGraph {
        pub(crate) fn update_and_launch(&self, host: &DecodeStepHostInputs) -> Result<Tensor> {
            copy_u32_inplace(&self.input_ids, &host.token_ids)?;
            copy_u32_inplace(&self.positions, &host.positions)?;
            copy_u32_inplace(&self.paged_step.slots, &host.slots)?;
            copy_u32_inplace(&self.paged_step.block_table, &host.block_table)?;
            copy_u32_inplace(&self.paged_step.seqlens_k, &host.seqlens_k)?;
            self.graph
                .0
                .launch()
                .map_err(|e| anyhow!("cuda_graph launch failed: {e}"))?;
            Ok(self.logits_out.clone())
        }
    }

    #[derive(Default)]
    pub(crate) struct DecodeGraphCache {
        entries: HashMap<(usize, usize), CapturedDecodeGraph>,
        /// Hit counter per `(batch_size, max_blocks_cap)` so 1-shot transient
        /// tail batch sizes (e.g. 63, 47, 30, 14 as requests finish) run eagerly
        /// instead of paying capture cost for a graph that is never replayed.
        seen_counts: HashMap<(usize, usize), u32>,
        disabled_reason: Option<String>,
    }

    impl Drop for DecodeGraphCache {
        fn drop(&mut self) {
            if let Some(first) = self.entries.values().next() {
                if let Device::Cuda(cd) = first.input_ids.device() {
                    let _ = cd.cuda_stream().synchronize();
                }
            }
            self.entries.clear();
        }
    }

    impl DecodeGraphCache {
        pub(crate) fn is_disabled(&self) -> bool {
            self.disabled_reason.is_some()
        }

        pub(crate) fn disable(&mut self, reason: String) {
            tracing::warn!("Disabling CUDA graph decode capture (falling back to eager paged-KV): {reason}");
            self.entries.clear();
            self.disabled_reason = Some(reason);
        }

        pub(crate) fn clear(&mut self) {
            self.entries.clear();
            self.seen_counts.clear();
        }

        /// Returns `true` if `(batch_size, max_blocks_cap)` should be captured now:
        /// immediately for power-of-2 batch sizes (`1, 2, 4, 8, 16, 32, 64, ...`),
        /// or on the 2nd occurrence for arbitrary batch sizes.
        pub(crate) fn should_capture(&mut self, host: &DecodeStepHostInputs) -> bool {
            let key = (host.batch_size, host.max_blocks_cap);
            let count = self.seen_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            host.batch_size.is_power_of_two() || *count >= 2
        }

        pub(crate) fn try_replay(
            &self,
            host: &DecodeStepHostInputs,
            pool_gen: u64,
        ) -> Result<Option<Tensor>> {
            let key = (host.batch_size, host.max_blocks_cap);
            let Some(entry) = self.entries.get(&key) else {
                return Ok(None);
            };
            if entry.pool_gen != pool_gen {
                return Ok(None);
            }
            Ok(Some(entry.update_and_launch(host)?))
        }

        /// Allocate static GPU buffers for `(batch_size, max_blocks_cap)`, run 1 eager
        /// warmup pass, then capture the CUDA graph on the same buffers.
        pub(crate) fn warmup_and_capture<F>(
            &mut self,
            device: &Device,
            host: &DecodeStepHostInputs,
            pool_gen: u64,
            mut run_forward: F,
        ) -> Result<Tensor>
        where
            F: FnMut(&Tensor, &Tensor, &PagedStep) -> Result<Tensor>,
        {
            let Device::Cuda(cuda_dev) = device else {
                bail!("cuda_graph requires a CUDA device");
            };
            let b = host.batch_size;
            let cap = host.max_blocks_cap;
            let cu_q: Vec<u32> = (0..=b as u32).collect();

            let input_ids = Tensor::from_vec(host.token_ids.clone(), (1, b), device)?;
            let positions = Tensor::from_vec(host.positions.clone(), b, device)?;
            let paged_step = PagedStep {
                slots: Tensor::from_vec(host.slots.clone(), b, device)?,
                block_table: Tensor::from_vec(host.block_table.clone(), (b, cap), device)?,
                seqlens_q: Tensor::from_vec(cu_q, b + 1, device)?,
                seqlens_k: Tensor::from_vec(host.seqlens_k.clone(), b + 1, device)?,
                max_q: 1,
                max_k: cap * PAGED_BLOCK_SIZE,
                max_block: host.max_block,
            };

            // Enable Candle's H2D parameter cache BEFORE the warmup pass so warmup
            // populates all constant device-parameter buffers (e.g. shapes/strides)
            // that the subsequent capture replays without H2D allocations.
            let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();

            // 1. Eager warmup pass: populates caches (evict_plan, compiled_qmatmul,
            //    norm_w_cache, inv_freq_cache, Candle H2D param cache, cuBLAS & FlashAttention workspaces).
            let warmup_logits = run_forward(&input_ids, &positions, &paged_step)?;

            let stream = cuda_dev.cuda_stream();
            stream
                .synchronize()
                .map_err(|e| anyhow!("cuda_graph pre-capture sync failed: {e}"))?;

            // 2. Capture the exact same decode step into a replayable CUDA graph.
            if let Err(e) = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
                self.disable(format!("begin_capture failed: {e}"));
                return Ok(warmup_logits);
            }

            let cap_res = run_forward(&input_ids, &positions, &paged_step);
            let end_res = stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );

            match (cap_res, end_res) {
                (Ok(logits_out), Ok(Some(graph))) => {
                    tracing::info!(
                        "Captured CUDA decode graph for batch_size={b}, max_blocks_cap={cap} (pool_gen={pool_gen})"
                    );
                    let entry = CapturedDecodeGraph {
                        input_ids,
                        positions,
                        paged_step,
                        logits_out: logits_out.clone(),
                        graph: SendCudaGraph(graph),
                        pool_gen,
                    };
                    // Launch once so `logits_out` is materialized for this step.
                    entry
                        .graph
                        .0
                        .launch()
                        .map_err(|e| anyhow!("cuda_graph initial launch failed: {e}"))?;
                    self.entries.insert((b, cap), entry);
                    Ok(logits_out)
                }
                (Err(e), _) => {
                    self.disable(format!("forward pass during capture failed: {e}"));
                    Ok(warmup_logits)
                }
                (_, Err(e)) => {
                    self.disable(format!("end_capture failed: {e}"));
                    Ok(warmup_logits)
                }
                (_, Ok(None)) => {
                    self.disable("end_capture returned empty graph".to_string());
                    Ok(warmup_logits)
                }
            }
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use super::*;

    #[derive(Default)]
    pub(crate) struct DecodeGraphCache;

    impl DecodeGraphCache {
        pub(crate) fn is_disabled(&self) -> bool {
            true
        }
        #[allow(dead_code)]
        pub(crate) fn disable(&mut self, _reason: String) {}
        pub(crate) fn clear(&mut self) {}
        pub(crate) fn should_capture(&mut self, _host: &DecodeStepHostInputs) -> bool {
            false
        }
        pub(crate) fn try_replay(
            &self,
            _host: &DecodeStepHostInputs,
            _pool_gen: u64,
        ) -> Result<Option<Tensor>> {
            Ok(None)
        }
        pub(crate) fn warmup_and_capture<F>(
            &mut self,
            _device: &Device,
            _host: &DecodeStepHostInputs,
            _pool_gen: u64,
            _run_forward: F,
        ) -> Result<Tensor>
        where
            F: FnMut(&Tensor, &Tensor, &PagedStep) -> Result<Tensor>,
        {
            Err(anyhow::anyhow!("CUDA graphs require the `cuda` feature"))
        }
    }
}

pub(crate) use imp::DecodeGraphCache;
