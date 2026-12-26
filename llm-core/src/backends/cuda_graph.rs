//! Model-agnostic, hardware-aware CUDA Graph capture & replay:
//!
//! 1. **Whole-graph decode capture (`DecodeGraphCache`)**: captures an entire
//!    decode step (including `PagedAttention`, `Mamba2`, `GatedDeltaNet`, `PleInput`/`PleLayer`,
//!    and multimodal pass-through ops) into ONE `cuGraphLaunch` driver call per
//!    `(batch_size, max_blocks_cap)`.
//! 2. **Piecewise / Segmented decode capture (`SegmentGraphCache`)**: when a model
//!    contains barrier ops that sync with host (e.g., `MoE` dynamic routing or
//!    CPU-offloaded embeddings / `PleInput` on VRAM-constrained GPUs), partitions
//!    the `ComputeGraph` into maximal contiguous capture-safe segments and captures
//!    each segment around the barrier ops.
//! 3. **Generic ATen IR capture (`IrGraphCache`)**: captures any fixed-shape
//!    HuggingFace-exported ATen IR graph (`AtenGraph` / `execute_ir_graph`) into
//!    a replayable CUDA graph keyed by input `(name, shape, dtype)`.
//!
//! Cross-hardware: compiled only with `--features cuda`; non-CUDA builds (Metal,
//! x86 AVX2/AVX-512, ARM64 NEON) compile zero-cost stubs.

#[cfg(feature = "cuda")]
use std::collections::HashMap;
use std::collections::HashSet;
use anyhow::Result;
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::{Device, Tensor};

use crate::backends::flash_paged::{PagedStep, PAGED_BLOCK_SIZE};
use crate::graph::ops::{ComputeGraph, Operator};

/// Minimum number of contiguous capture-safe ops to justify a segmented CUDA graph.
const MIN_SEGMENT_OPS: usize = 4;

/// Whether CUDA Graphs are enabled via environment (`LLM_CUDA_GRAPH`, default: on).
/// Held while a CUDA graph is being recorded and while a CUDA device is being
/// opened or closed. Both synchronize the whole context (closing one does it
/// inside `cublasDestroy`), which invalidates a recording in progress on any
/// other thread of the process.
pub(crate) fn capture_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // The lock guards no data, so a panic elsewhere leaves nothing to distrust.
    LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Opens a CUDA device with its own stream; see [`capture_guard`].
pub(crate) fn open_cuda(ordinal: usize) -> candle_core::Result<Device> {
    let _no_recording = capture_guard();
    if let Ok(mut closed) = CLOSED.lock() {
        closed.clear();
    }
    Device::new_cuda_with_stream(ordinal)
}

/// Devices whose backend is gone. The last handle must not be dropped at an
/// arbitrary moment (see [`capture_guard`]), so it waits here for the next
/// [`open_cuda`]; what is left at process exit goes with the process.
static CLOSED: std::sync::Mutex<Vec<Device>> = std::sync::Mutex::new(Vec::new());

/// Call when a backend is dropped, with a handle to its device.
pub(crate) fn close_later(device: &Device) {
    if let (Device::Cuda(_), Ok(mut closed)) = (device, CLOSED.lock()) {
        closed.push(device.clone());
    }
}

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

/// Purely structural per-operator check: returns `true` iff `op` can be safely
/// captured inside a CUDA graph during a pure decode step (no CPU-GPU syncs).
///
/// - `Embed` and `PleInput` are capture-safe iff their lookup tables live on GPU.
/// - `Mamba2` and `GatedDeltaNet` are capture-safe via fixed-address `SsmStatePool`.
/// - Multimodal ops (`VisualEmbed`, `SpliceTensors`, `AudioEmbed`, `SpliceAudioTensors`,
///   `DeepStackFuse`) are capture-safe on pure text decode where `batch.media` is empty.
/// - `MoE` is capture-safe on its fused decode path; the backend's per-op
///   residency check (`op_ok`) rejects MoE layers that group tokens on the host.
/// - Any op whose weights are host-resident (partial offload) is rejected by `op_ok`.
pub(crate) fn op_is_capture_safe(op: &Operator, embed_on_gpu: bool, ple_on_gpu: bool) -> bool {
    match op {
        Operator::Embed { .. } => embed_on_gpu,
        Operator::PleInput { .. } => ple_on_gpu,
        Operator::VisualEmbed { .. }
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
        | Operator::Mamba2 { .. }
        | Operator::GatedDeltaNet { .. }
        | Operator::CausalConv1d { .. }
        | Operator::GatedDeltaRule { .. }
        | Operator::LinearRecurrence { .. }
        | Operator::Activation { .. }
        | Operator::GatedActivation { .. }
        | Operator::AddRmsNorm { .. }
        | Operator::Mul { .. }
        | Operator::Add { .. }
        | Operator::Sub { .. }
        | Operator::Div { .. }
        | Operator::Scale { .. }
        | Operator::TensorScale { .. }
        | Operator::Softcap { .. }
        | Operator::Slice { .. }
        | Operator::PleLayer { .. }
        | Operator::MoE { .. } => true,
        // These read indices back to the host.
        Operator::Aten { target, .. } => {
            !["llm.expert_linear.", "aten.index.", "aten.index_put", "aten.nonzero", "aten._local_scalar_dense", "aten.item"].iter().any(|t| target.starts_with(t))
        }
        _ => false,
    }
}

/// Returns `true` iff the entire `ComputeGraph` can be captured as one whole CUDA graph.
pub(crate) fn graph_ops_capture_safe(
    graph: &ComputeGraph,
    embed_on_gpu: bool,
    ple_on_gpu: bool,
    op_ok: &[bool],
) -> bool {
    !graph.ops.is_empty()
        && graph
            .ops
            .iter()
            .enumerate()
            .all(|(i, op)| op_capture_ok(op, i, embed_on_gpu, ple_on_gpu, op_ok))
}

/// Static op rule AND the backend's per-op residency verdict (`op_ok[i]`,
/// missing entries count as ok).
fn op_capture_ok(op: &Operator, i: usize, embed_on_gpu: bool, ple_on_gpu: bool, op_ok: &[bool]) -> bool {
    op_is_capture_safe(op, embed_on_gpu, ple_on_gpu) && op_ok.get(i).copied().unwrap_or(true)
}

/// Returns `true` if the graph contains any stateful recurrent SSM/DeltaNet op.
pub(crate) fn graph_has_ssm_ops(graph: &ComputeGraph) -> bool {
    graph
        .ops
        .iter()
        .any(|op| {
            matches!(
                op,
                Operator::Mamba2 { .. } | Operator::GatedDeltaNet { .. } | Operator::CausalConv1d { .. } | Operator::GatedDeltaRule { .. } | Operator::LinearRecurrence { .. }
            )
        })
}

/// Largest decode batch captured as a CUDA graph (`LLM_CUDA_GRAPH_MAX_BATCH`,
/// default 8). Ops with batch-dependent strategies (MoE) read this to keep
/// captured batch sizes on their sync-free path.
pub(crate) fn max_capture_batch() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLM_CUDA_GRAPH_MAX_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
    })
}

/// One segment in a piecewise-captured execution plan.
#[derive(Debug, Clone)]
pub(crate) enum ExecSegment {
    /// A contiguous range `[start_op..end_op)` of capture-safe ops with its
    /// boundary live-in and live-out activation names.
    CaptureSafe {
        seg_idx: usize,
        start_op: usize,
        end_op: usize,
        live_ins: Vec<String>,
        live_outs: Vec<String>,
    },
    /// A single barrier op (e.g. `MoE`, CPU-offloaded `PleInput`/`Embed`) or tiny fragment.
    Eager { op_idx: usize },
}

/// Partition `graph.ops` into maximal contiguous capture-safe segments separated
/// by eager barrier ops. Computes exact live-in and live-out tensor names for each
/// captured segment so boundary tensors can be staged via async D2D copies.
pub(crate) fn partition_graph_segments(
    graph: &ComputeGraph,
    embed_on_gpu: bool,
    ple_on_gpu: bool,
    op_ok: &[bool],
) -> Vec<ExecSegment> {
    let n = graph.ops.len();
    // Precompute every op's inputs and outputs.
    let op_ins: Vec<Vec<String>> = graph.ops.iter().map(|o| o.input_names()).collect();
    let op_outs: Vec<Vec<String>> = graph.ops.iter().map(|o| o.output_names()).collect();

    let mut segments = Vec::new();
    let mut seg_idx = 0usize;
    let mut i = 0usize;
    let mut produced_before: HashSet<String> = HashSet::new();
    produced_before.insert("input_ids".to_string());
    produced_before.insert("position_ids".to_string());
    produced_before.insert("pixel_values".to_string());
    produced_before.insert("audio_values".to_string());

    while i < n {
        if !op_capture_ok(&graph.ops[i], i, embed_on_gpu, ple_on_gpu, op_ok) {
            for name in &op_outs[i] {
                produced_before.insert(name.clone());
            }
            segments.push(ExecSegment::Eager { op_idx: i });
            i += 1;
            continue;
        }
        let start = i;
        while i < n && op_capture_ok(&graph.ops[i], i, embed_on_gpu, ple_on_gpu, op_ok) {
            i += 1;
        }
        let end = i;
        if end - start < MIN_SEGMENT_OPS {
            for op_idx in start..end {
                for name in &op_outs[op_idx] {
                    produced_before.insert(name.clone());
                }
                segments.push(ExecSegment::Eager { op_idx });
            }
            continue;
        }

        // Compute live-ins: inputs read inside [start..end) that were actually produced
        // before `start` (ignoring unused/dummy names such as shared-KV placeholder refs)
        // and not produced inside [start..end) before use.
        let mut produced_in_seg: HashSet<String> = HashSet::new();
        let mut live_in_set: HashSet<String> = HashSet::new();
        for idx in start..end {
            for name in &op_ins[idx] {
                if name != "input_ids"
                    && name != "pixel_values"
                    && name != "audio_values"
                    && !produced_in_seg.contains(name)
                    && produced_before.contains(name)
                {
                    live_in_set.insert(name.clone());
                }
            }
            for name in &op_outs[idx] {
                produced_in_seg.insert(name.clone());
            }
        }
        for name in &produced_in_seg {
            produced_before.insert(name.clone());
        }

        // Compute live-outs: outputs produced in [start..end) that are either
        // "logits" or read by any op at index >= end.
        let mut needed_after: HashSet<String> = HashSet::new();
        needed_after.insert("logits".to_string());
        for idx in end..n {
            for name in &op_ins[idx] {
                needed_after.insert(name.clone());
            }
        }
        let mut live_ins: Vec<String> = live_in_set.into_iter().collect();
        live_ins.sort();
        let mut live_outs: Vec<String> = produced_in_seg
            .into_iter()
            .filter(|name| needed_after.contains(name))
            .collect();
        live_outs.sort();

        segments.push(ExecSegment::CaptureSafe {
            seg_idx,
            start_op: start,
            end_op: end,
            live_ins,
            live_outs,
        });
        seg_idx += 1;
    }

    segments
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
    /// Empty when the model has no SSM/DeltaNet ops; otherwise `[batch_size]` slots >= 1.
    pub seq_slots: Vec<u32>,
}

impl DecodeStepHostInputs {
    pub(crate) fn build(
        token_ids: &[u32],
        block_tables: &[Vec<crate::types::BlockId>],
        seq_lens_before: &[usize],
        seq_slots: Vec<u32>,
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
            seq_slots,
        })
    }
}

#[cfg(feature = "cuda")]
mod imp {
    use super::*;
    use anyhow::{anyhow, bail};
    use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaGraph, DevicePtr};

    /// Return memory held by the device's CUDA-graph memory pool. Allocations
    /// made during capture live in that pool; destroying a graph releases its
    /// memory back to the pool, NOT to ordinary allocations, so without a trim
    /// every capture/eviction cycle permanently shrinks usable VRAM.
    /// Ends a recording. cudarc reports an error left behind by an earlier
    /// call before it ends the capture; the stream would then stay in capture
    /// mode and block the whole context, so a failed end is repeated and the
    /// leftover error cleared.
    fn finish_capture(
        stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
        flags: sys::CUgraphInstantiate_flags,
    ) -> std::result::Result<Option<CudaGraph>, candle_core::cuda_backend::cudarc::driver::DriverError> {
        let res = stream.end_capture(flags);
        if res.is_err() {
            let _ = stream.end_capture(flags);
            let _ = stream.context().check_err();
        }
        res
    }

    pub(crate) fn trim_graph_memory(device: &Device) {
        if let Device::Cuda(cd) = device {
            let stream = cd.cuda_stream();
            let ctx = stream.context();
            if ctx.bind_to_thread().is_ok() {
                let _ = stream.synchronize();
                // SAFETY: valid device handle from a live context bound to this
                // thread; trimming only releases unused graph-pool memory.
                unsafe {
                    let _ = sys::cuDeviceGraphMemTrim(ctx.cu_device());
                }
            }
        }
    }
    use candle_core::Storage;

    /// `CudaGraph` is `!Send`/`!Sync` in `cudarc` because concurrent graph launches
    /// without external synchronization are unsafe. All caches are stored behind
    /// `parking_lot::Mutex` and executed serially.
    struct SendCudaGraph(CudaGraph);
    // SAFETY: All access to `SendCudaGraph` is serialized by its owning Mutex.
    unsafe impl Send for SendCudaGraph {}
    // SAFETY: All access to `SendCudaGraph` is serialized by its owning Mutex.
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

    /// Safe async D2D copy into a fixed-address contiguous GPU staging buffer of matching shape/dtype.
    fn copy_tensor_inplace(dst: &Tensor, src: &Tensor) -> Result<()> {
        if dst.id() == src.id() {
            return Ok(());
        }
        let src_c = if src.is_contiguous() {
            src.clone()
        } else {
            src.contiguous()?
        };
        if dst.rank() == 0 {
            dst.reshape(1)?.slice_set(&src_c.reshape(1)?, 0, 0)?;
        } else {
            dst.slice_set(&src_c, 0, 0)?;
        }
        Ok(())
    }

    /// Shared fixed-address GPU step inputs for a `(batch_size, max_blocks_cap)` bucket.
    pub(crate) struct StepGpuBuffers {
        pub input_ids: Tensor,
        pub positions: Tensor,
        pub paged_step: PagedStep,
        pub seq_slots: Option<Tensor>,
    }

    impl StepGpuBuffers {
        fn allocate(device: &Device, host: &DecodeStepHostInputs, use_scratch_ssm: bool) -> Result<Self> {
            let b = host.batch_size;
            let cap = host.max_blocks_cap;
            let cu_q: Vec<u32> = (0..=b as u32).collect();
            let seq_slots = if host.seq_slots.is_empty() {
                None
            } else if use_scratch_ssm {
                // Scratch slot 0 protects real sequences' SSM states during warmup+capture.
                Some(Tensor::from_vec(vec![0u32; b], b, device)?)
            } else {
                Some(Tensor::from_vec(host.seq_slots.clone(), b, device)?)
            };
            Ok(Self {
                input_ids: Tensor::from_vec(host.token_ids.clone(), (1, b), device)?,
                positions: Tensor::from_vec(host.positions.clone(), b, device)?,
                paged_step: PagedStep {
                    slots: Tensor::from_vec(host.slots.clone(), b, device)?,
                    block_table: Tensor::from_vec(host.block_table.clone(), (b, cap), device)?,
                    seqlens_q: Tensor::from_vec(cu_q, b + 1, device)?,
                    seqlens_k: Tensor::from_vec(host.seqlens_k.clone(), b + 1, device)?,
                    max_q: 1,
                    max_k: cap * PAGED_BLOCK_SIZE,
                    max_block: host.max_block,
                    compact: None,
                    packed_q: Default::default(),
                },
                seq_slots,
            })
        }

        fn upload_from_host(&self, host: &DecodeStepHostInputs, use_scratch_ssm: bool) -> Result<()> {
            copy_u32_inplace(&self.input_ids, &host.token_ids)?;
            copy_u32_inplace(&self.positions, &host.positions)?;
            copy_u32_inplace(&self.paged_step.slots, &host.slots)?;
            copy_u32_inplace(&self.paged_step.block_table, &host.block_table)?;
            copy_u32_inplace(&self.paged_step.seqlens_k, &host.seqlens_k)?;
            if let Some(ref ss) = self.seq_slots {
                if use_scratch_ssm {
                    let zeros = vec![0u32; host.batch_size];
                    copy_u32_inplace(ss, &zeros)?;
                } else {
                    copy_u32_inplace(ss, &host.seq_slots)?;
                }
            }
            Ok(())
        }
    }

    // -------------------------------------------------------------------------
    // 1. Whole-Graph Decode Cache
    // -------------------------------------------------------------------------

    pub(crate) struct CapturedDecodeGraph {
        /// Declared FIRST so `cuGraphExecDestroy` runs BEFORE captured tensors are freed.
        graph: SendCudaGraph,
        bufs: StepGpuBuffers,
        logits_out: Tensor,
        pool_gen: u64,
        /// Recency stamp for LRU eviction.
        last_used: std::sync::atomic::AtomicU64,
    }

    fn next_stamp() -> u64 {
        static CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        CLOCK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    /// Largest decode batch captured as a CUDA graph (`LLM_CUDA_GRAPH_MAX_BATCH`).
    pub(crate) fn max_graph_batch() -> usize {
        super::max_capture_batch()
    }

    /// Captured decode graphs kept at once (each owns its activation memory).
    fn max_cached_graphs() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("LLM_CUDA_GRAPH_MAX").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(4)
        })
    }

    impl CapturedDecodeGraph {
        fn update_and_launch(&self, host: &DecodeStepHostInputs) -> Result<Tensor> {
            self.bufs.upload_from_host(host, false)?;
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
        seen_counts: HashMap<(usize, usize), u32>,
        disabled_reason: Option<String>,
    }

    impl Drop for DecodeGraphCache {
        fn drop(&mut self) {
            if let Some(first) = self.entries.values().next() {
                if let Device::Cuda(cd) = first.bufs.input_ids.device() {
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
            // Graphs pay off where launch overhead dominates (small decode
            // batches); at large batches kernel time dominates, so capturing
            // only costs VRAM (each graph owns its activations). Measured on
            // Qwen3.5-4B: identical throughput at 32 sequences with or without
            // graphs, but OOM under mixed load with them.
            if host.batch_size > max_graph_batch() {
                return false;
            }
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
            entry.last_used.store(next_stamp(), std::sync::atomic::Ordering::Relaxed);
            Ok(Some(entry.update_and_launch(host)?))
        }

        /// Allocate static GPU buffers for `(batch_size, max_blocks_cap)`, run 1 eager
        /// warmup pass, then capture the CUDA graph on the same buffers.
        ///
        /// When `host.seq_slots` is non-empty (SSM / DeltaNet), warmup and capture run
        /// against reserved scratch slot `0` so real sequences' recurrent states are
        /// untouched; real `host.seq_slots` are uploaded immediately before the first
        /// real graph launch.
        pub(crate) fn warmup_and_capture<F>(
            &mut self,
            device: &Device,
            host: &DecodeStepHostInputs,
            pool_gen: u64,
            mut run_forward: F,
        ) -> Result<Tensor>
        where
            F: FnMut(&Tensor, &Tensor, &PagedStep, Option<&Tensor>) -> Result<Tensor>,
        {
            let Device::Cuda(cuda_dev) = device else {
                bail!("cuda_graph requires a CUDA device");
            };
            let b = host.batch_size;
            let cap = host.max_blocks_cap;
            let has_ssm = !host.seq_slots.is_empty();
            let bufs = StepGpuBuffers::allocate(device, host, has_ssm)?;

            let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();

            // 1. Eager warmup pass (uses scratch slot 0 when SSM is present).
            let warmup_logits = run_forward(
                &bufs.input_ids,
                &bufs.positions,
                &bufs.paged_step,
                bufs.seq_slots.as_ref(),
            )?;

            let stream = cuda_dev.cuda_stream();
            stream
                .synchronize()
                .map_err(|e| anyhow!("cuda_graph pre-capture sync failed: {e}"))?;

            // 2. Capture the exact same decode step into a replayable CUDA graph.
            let recording = super::capture_guard();
            if let Err(e) = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
                self.disable(format!("begin_capture failed: {e}"));
                if has_ssm {
                    bufs.upload_from_host(host, false)?;
                    return run_forward(
                        &bufs.input_ids,
                        &bufs.positions,
                        &bufs.paged_step,
                        bufs.seq_slots.as_ref(),
                    );
                }
                return Ok(warmup_logits);
            }

            let cap_res = run_forward(
                &bufs.input_ids,
                &bufs.positions,
                &bufs.paged_step,
                bufs.seq_slots.as_ref(),
            );
            let end_res = finish_capture(&stream, sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
            drop(recording);

            match (cap_res, end_res) {
                (Ok(logits_out), Ok(Some(graph))) => {
                    tracing::info!(
                        "Captured CUDA decode graph for batch_size={b}, max_blocks_cap={cap} (pool_gen={pool_gen}, ssm={has_ssm})"
                    );
                    let entry = CapturedDecodeGraph {
                        graph: SendCudaGraph(graph),
                        bufs,
                        logits_out: logits_out.clone(),
                        pool_gen,
                        last_used: std::sync::atomic::AtomicU64::new(next_stamp()),
                    };
                    if has_ssm {
                        // Upload real sequence slots before the real launch so recurrent
                        // states advance exactly once for this decode token.
                        entry.bufs.upload_from_host(host, false)?;
                    }
                    if let Err(e) = entry.graph.0.launch() {
                        // e.g. OUT_OF_MEMORY instantiating the graph's own
                        // activation memory: free every captured graph and
                        // serve this step eagerly instead of failing it.
                        let CapturedDecodeGraph { graph, bufs, logits_out: captured, .. } = entry;
                        drop(graph);
                        // Tensors allocated during capture are graph memory
                        // nodes that only materialize on the first launch,
                        // which failed: freeing them would free addresses
                        // that were never allocated (CUDA_ERROR_INVALID_VALUE
                        // on the next call). Forget them instead.
                        std::mem::forget(captured);
                        std::mem::forget(logits_out);
                        self.disable(format!("initial launch failed: {e}"));
                        if has_ssm {
                            return run_forward(&bufs.input_ids, &bufs.positions, &bufs.paged_step, bufs.seq_slots.as_ref());
                        }
                        return Ok(warmup_logits);
                    }
                    // Bounded LRU set: every captured graph owns its activation
                    // memory, so an unbounded cache exhausts VRAM.
                    let max = max_cached_graphs();
                    while self.entries.len() >= max {
                        let Some(oldest) = self
                            .entries
                            .iter()
                            .min_by_key(|(_, e)| e.last_used.load(std::sync::atomic::Ordering::Relaxed))
                            .map(|(k, _)| *k)
                        else {
                            break;
                        };
                        if let Device::Cuda(cd) = device {
                            let _ = cd.cuda_stream().synchronize();
                        }
                        self.entries.remove(&oldest);
                    }
                    // Replacing a graph for the same key (e.g. after a pool
                    // grew) destroys the old exec: wait for its last launch.
                    if self.entries.contains_key(&(b, cap)) {
                        if let Device::Cuda(cd) = device {
                            let _ = cd.cuda_stream().synchronize();
                        }
                        self.entries.remove(&(b, cap));
                    }
                    self.entries.insert((b, cap), entry);
                    trim_graph_memory(device);
                    Ok(logits_out)
                }
                (Err(e), _) => {
                    self.disable(format!("forward pass during capture failed: {e}"));
                    if has_ssm {
                        bufs.upload_from_host(host, false)?;
                        return run_forward(
                            &bufs.input_ids,
                            &bufs.positions,
                            &bufs.paged_step,
                            bufs.seq_slots.as_ref(),
                        );
                    }
                    Ok(warmup_logits)
                }
                (_, Err(e)) => {
                    self.disable(format!("end_capture failed: {e}"));
                    if has_ssm {
                        bufs.upload_from_host(host, false)?;
                        return run_forward(
                            &bufs.input_ids,
                            &bufs.positions,
                            &bufs.paged_step,
                            bufs.seq_slots.as_ref(),
                        );
                    }
                    Ok(warmup_logits)
                }
                (_, Ok(None)) => {
                    self.disable("end_capture returned empty graph".to_string());
                    if has_ssm {
                        bufs.upload_from_host(host, false)?;
                        return run_forward(
                            &bufs.input_ids,
                            &bufs.positions,
                            &bufs.paged_step,
                            bufs.seq_slots.as_ref(),
                        );
                    }
                    Ok(warmup_logits)
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Piecewise / Segmented Decode Graph Cache (for MoE & CPU-embed hybrids)
    // -------------------------------------------------------------------------

    struct CapturedSegmentGraph {
        /// Declared FIRST so `cuGraphExecDestroy` runs BEFORE captured tensors are freed.
        graph: SendCudaGraph,
        live_in_bufs: Vec<(String, Tensor)>,
        live_out_bufs: Vec<(String, Tensor)>,
        pool_gen: u64,
    }

    #[derive(Default)]
    pub(crate) struct SegmentGraphCache {
        /// Shared step GPU buffers per `(batch_size, max_blocks_cap)` — uploaded ONCE per decode step
        /// — and when that step shape last ran, for LRU eviction.
        step_bufs: HashMap<(usize, usize), (StepGpuBuffers, u64)>,
        /// Captured segment graphs keyed by `(seg_idx, batch_size, max_blocks_cap)`.
        entries: HashMap<(usize, usize, usize), CapturedSegmentGraph>,
        seen_counts: HashMap<(usize, usize), u32>,
        disabled_reason: Option<String>,
    }

    impl Drop for SegmentGraphCache {
        fn drop(&mut self) {
            if let Some((first, _)) = self.step_bufs.values().next() {
                if let Device::Cuda(cd) = first.input_ids.device() {
                    let _ = cd.cuda_stream().synchronize();
                }
            }
            self.entries.clear();
            self.step_bufs.clear();
        }
    }

    impl SegmentGraphCache {
        pub(crate) fn is_disabled(&self) -> bool {
            self.disabled_reason.is_some()
        }

        #[cfg(test)]
        pub(crate) fn step_shapes(&self) -> Vec<(usize, usize)> {
            self.step_bufs.keys().copied().collect()
        }

        pub(crate) fn disable(&mut self, reason: String) {
            tracing::warn!("Disabling segmented CUDA graph capture (falling back to eager): {reason}");
            self.entries.clear();
            self.disabled_reason = Some(reason);
        }

        /// Stop capturing WITHOUT destroying the captured graphs: called in
        /// the middle of a step, whose earlier segments' outputs live in the
        /// other graphs' memory and are still read by this step. The graphs
        /// are freed by `reap_disabled` before the next step.
        fn disable_deferred(&mut self, reason: String) {
            tracing::warn!("Disabling segmented CUDA graph capture (falling back to eager): {reason}");
            self.disabled_reason = Some(reason);
        }

        /// Free graphs left alive by `disable_deferred` (between steps).
        pub(crate) fn reap_disabled(&mut self, device: &Device) {
            if self.disabled_reason.is_some() && !self.entries.is_empty() {
                if let Device::Cuda(cd) = device {
                    let _ = cd.cuda_stream().synchronize();
                }
                self.entries.clear();
                trim_graph_memory(device);
            }
        }

        pub(crate) fn clear(&mut self) {
            self.entries.clear();
            self.step_bufs.clear();
            self.seen_counts.clear();
        }

        pub(crate) fn should_capture(&mut self, host: &DecodeStepHostInputs) -> bool {
            // Graphs pay off where launch overhead dominates (small decode
            // batches); at large batches kernel time dominates, so capturing
            // only costs VRAM (each graph owns its activations). Measured on
            // Qwen3.5-4B: identical throughput at 32 sequences with or without
            // graphs, but OOM under mixed load with them.
            if host.batch_size > max_graph_batch() {
                return false;
            }
            let key = (host.batch_size, host.max_blocks_cap);
            let count = self.seen_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            host.batch_size.is_power_of_two() || *count >= 2
        }

        /// Ensure shared step GPU buffers exist for `(batch_size, max_blocks_cap)` and upload
        /// this decode step's host inputs once. Runs before the step's first segment, so it is
        /// also where the graphs of step shapes not seen for longest are dropped: each graph
        /// owns its activation memory, and long contexts keep bringing new shapes.
        pub(crate) fn prepare_step(
            &mut self,
            device: &Device,
            host: &DecodeStepHostInputs,
        ) -> Result<()> {
            let key = (host.batch_size, host.max_blocks_cap);
            if let Some((bufs, last_used)) = self.step_bufs.get_mut(&key) {
                *last_used = next_stamp();
                return bufs.upload_from_host(host, false);
            }
            while self.step_bufs.len() >= max_cached_graphs() {
                let Some(oldest) = self.step_bufs.iter().min_by_key(|(_, (_, used))| *used).map(|(k, _)| *k) else {
                    break;
                };
                if let Device::Cuda(cd) = device {
                    let _ = cd.cuda_stream().synchronize();
                }
                self.entries.retain(|&(_, b, cap), _| (b, cap) != oldest);
                self.step_bufs.remove(&oldest);
                trim_graph_memory(device);
            }
            let bufs = StepGpuBuffers::allocate(device, host, false)?;
            self.step_bufs.insert(key, (bufs, next_stamp()));
            Ok(())
        }

        /// Replay or capture one `ExecSegment::CaptureSafe` segment.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn run_or_capture_segment<F>(
            &mut self,
            device: &Device,
            host: &DecodeStepHostInputs,
            pool_gen: u64,
            seg_idx: usize,
            live_ins: &[(String, Tensor)],
            live_out_names: &[String],
            mut run_segment: F,
        ) -> Result<Vec<(String, Tensor)>>
        where
            F: FnMut(
                &[(String, Tensor)],
                &Tensor,
                &Tensor,
                &PagedStep,
                Option<&Tensor>,
            ) -> Result<Vec<(String, Tensor)>>,
        {
            let b = host.batch_size;
            let cap = host.max_blocks_cap;
            let seg_key = (seg_idx, b, cap);

            // Fast path: replay cached segment graph.
            if let Some(entry) = self.entries.get(&seg_key) {
                if entry.pool_gen == pool_gen
                    && entry.live_in_bufs.len() == live_ins.len()
                    && entry
                        .live_in_bufs
                        .iter()
                        .zip(live_ins.iter())
                        .all(|((_, dst), (_, src))| {
                            dst.dims() == src.dims() && dst.dtype() == src.dtype()
                        })
                {
                    for ((_, dst), (_, src)) in entry.live_in_bufs.iter().zip(live_ins.iter()) {
                        copy_tensor_inplace(dst, src)?;
                    }
                    entry
                        .graph
                        .0
                        .launch()
                        .map_err(|e| anyhow!("cuda_graph segment #{seg_idx} launch failed: {e}"))?;
                    return Ok(entry.live_out_bufs.clone());
                }
            }

            let Device::Cuda(cuda_dev) = device else {
                bail!("cuda_graph segment requires a CUDA device");
            };
            let Some((bufs, _)) = self.step_bufs.get(&(b, cap)) else {
                bail!("cuda_graph segment: prepare_step was not called");
            };

            // Capture was disabled earlier in this step (`disable_deferred`):
            // run the remaining segments eagerly instead of capturing them.
            if self.disabled_reason.is_some() {
                let ins: Vec<(String, Tensor)> = live_ins
                    .iter()
                    .map(|(n, t)| Ok((n.clone(), if t.device().is_cpu() { t.to_device(device)? } else { t.clone() })))
                    .collect::<Result<_>>()?;
                if !host.seq_slots.is_empty() {
                    bufs.upload_from_host(host, false)?;
                }
                return run_segment(&ins, &bufs.input_ids, &bufs.positions, &bufs.paged_step, bufs.seq_slots.as_ref());
            }

            // Allocate fixed-address contiguous GPU staging buffers for each live-in tensor.
            let mut in_bufs: Vec<(String, Tensor)> = Vec::with_capacity(live_ins.len());
            for (name, t) in live_ins {
                let on_gpu = if t.device().is_cpu() {
                    t.to_device(device)?
                } else {
                    t.clone()
                };
                let buf = on_gpu.contiguous()?.copy()?;
                in_bufs.push((name.clone(), buf));
            }

            let has_ssm = !host.seq_slots.is_empty();
            if has_ssm {
                bufs.upload_from_host(host, true)?;
            }

            let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();

            // 1. Warmup pass.
            let warmup_outs = run_segment(
                &in_bufs,
                &bufs.input_ids,
                &bufs.positions,
                &bufs.paged_step,
                bufs.seq_slots.as_ref(),
            )?;

            let stream = cuda_dev.cuda_stream();
            stream
                .synchronize()
                .map_err(|e| anyhow!("cuda_graph segment #{seg_idx} pre-capture sync failed: {e}"))?;

            // 2. Capture pass.
            let recording = super::capture_guard();
            if let Err(e) = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
                let res = if has_ssm {
                    bufs.upload_from_host(host, false)?;
                    run_segment(
                        &in_bufs,
                        &bufs.input_ids,
                        &bufs.positions,
                        &bufs.paged_step,
                        bufs.seq_slots.as_ref(),
                    )
                } else {
                    Ok(warmup_outs)
                };
                self.disable_deferred(format!("segment #{seg_idx} begin_capture failed: {e}"));
                return res;
            }

            let cap_res = run_segment(
                &in_bufs,
                &bufs.input_ids,
                &bufs.positions,
                &bufs.paged_step,
                bufs.seq_slots.as_ref(),
            );
            let end_res = finish_capture(&stream, sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
            drop(recording);

            match (cap_res, end_res) {
                (Ok(out_bufs), Ok(Some(graph))) if out_bufs.len() == live_out_names.len() => {
                    tracing::info!(
                        "Captured CUDA decode segment #{seg_idx} for batch_size={b}, max_blocks_cap={cap} ({} in, {} out, pool_gen={pool_gen})",
                        in_bufs.len(),
                        out_bufs.len()
                    );
                    let entry = CapturedSegmentGraph {
                        graph: SendCudaGraph(graph),
                        live_in_bufs: in_bufs,
                        live_out_bufs: out_bufs.clone(),
                        pool_gen,
                    };
                    if has_ssm {
                        bufs.upload_from_host(host, false)?;
                    }
                    if let Err(e) = entry.graph.0.launch() {
                        // Same recovery as the whole-graph path: free the
                        // captured graphs and serve this segment eagerly.
                        let CapturedSegmentGraph { graph, live_in_bufs, live_out_bufs, .. } = entry;
                        drop(graph);
                        // Capture-allocated outputs never materialized (the
                        // first launch failed): forget rather than free them.
                        std::mem::forget(live_out_bufs);
                        std::mem::forget(out_bufs);
                        let res = if has_ssm {
                            run_segment(
                                &live_in_bufs,
                                &bufs.input_ids,
                                &bufs.positions,
                                &bufs.paged_step,
                                bufs.seq_slots.as_ref(),
                            )
                        } else {
                            Ok(warmup_outs)
                        };
                        self.disable_deferred(format!("segment #{seg_idx} initial launch failed: {e}"));
                        return res;
                    }
                    if self.entries.contains_key(&seg_key) {
                        if let Device::Cuda(cd) = device {
                            let _ = cd.cuda_stream().synchronize();
                        }
                        self.entries.remove(&seg_key);
                    }
                    self.entries.insert(seg_key, entry);
                    Ok(out_bufs)
                }
                (Err(e), _) => {
                    let res = if has_ssm {
                        bufs.upload_from_host(host, false)?;
                        run_segment(
                            &in_bufs,
                            &bufs.input_ids,
                            &bufs.positions,
                            &bufs.paged_step,
                            bufs.seq_slots.as_ref(),
                        )
                    } else {
                        Ok(warmup_outs)
                    };
                    self.disable_deferred(format!("segment #{seg_idx} capture failed: {e}"));
                    res
                }
                (_, Err(e)) => {
                    let res = if has_ssm {
                        bufs.upload_from_host(host, false)?;
                        run_segment(
                            &in_bufs,
                            &bufs.input_ids,
                            &bufs.positions,
                            &bufs.paged_step,
                            bufs.seq_slots.as_ref(),
                        )
                    } else {
                        Ok(warmup_outs)
                    };
                    self.disable_deferred(format!("segment #{seg_idx} end_capture failed: {e}"));
                    res
                }
                _ => {
                    let res = if has_ssm {
                        bufs.upload_from_host(host, false)?;
                        run_segment(
                            &in_bufs,
                            &bufs.input_ids,
                            &bufs.positions,
                            &bufs.paged_step,
                            bufs.seq_slots.as_ref(),
                        )
                    } else {
                        Ok(warmup_outs)
                    };
                    self.disable_deferred(format!("segment #{seg_idx} end_capture returned empty graph"));
                    res
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Generic ATen IR CUDA Graph Cache
    // -------------------------------------------------------------------------

    type IrSigKey = Vec<(String, Vec<usize>, DType)>;

    struct CapturedIrGraph {
        /// Declared FIRST so `cuGraphExecDestroy` runs BEFORE captured tensors are freed.
        graph: SendCudaGraph,
        input_bufs: Vec<(String, Tensor)>,
        output_bufs: Vec<Tensor>,
        /// Recency stamp for LRU eviction.
        last_used: u64,
    }

    /// Copies in memory of their own. The graph's buffers are written again by
    /// its next run, while callers keep results (several images of one prompt).
    fn detach(outs: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(outs.iter().map(|t| t.force_contiguous()).collect::<candle_core::Result<_>>()?)
    }

    #[derive(Default)]
    pub(crate) struct IrGraphCache {
        entries: HashMap<IrSigKey, CapturedIrGraph>,
        disabled_reason: Option<String>,
    }

    impl Drop for IrGraphCache {
        fn drop(&mut self) {
            if let Some(first) = self.entries.values().next() {
                if let Some((_, t)) = first.input_bufs.first() {
                    if let Device::Cuda(cd) = t.device() {
                        let _ = cd.cuda_stream().synchronize();
                    }
                }
            }
            self.entries.clear();
        }
    }

    impl IrGraphCache {
        #[cfg(test)]
        pub(crate) fn len(&self) -> usize {
            self.entries.len()
        }

        /// Execute a pure functional IR graph (`inputs -> Vec<Tensor>`), automatically
        /// capturing and replaying a CUDA graph per unique `(name, shape, dtype)` signature.
        /// Falls back transparently to eager execution if non-CUDA or if any op host-syncs.
        pub(crate) fn run_or_capture<F>(
            &mut self,
            device: &Device,
            inputs: HashMap<String, Tensor>,
            mut run_fn: F,
        ) -> Result<Vec<Tensor>>
        where
            F: FnMut(HashMap<String, Tensor>) -> Result<Vec<Tensor>>,
        {
            let Device::Cuda(cuda_dev) = device else {
                return run_fn(inputs);
            };
            if !is_enabled()
                || self.disabled_reason.is_some()
                || inputs.is_empty()
                || inputs.values().any(|t| !matches!(t.device(), Device::Cuda(_)))
            {
                return run_fn(inputs);
            }

            let mut sorted: Vec<(String, Tensor)> = inputs.into_iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            let key: IrSigKey = sorted
                .iter()
                .map(|(n, t)| (n.clone(), t.dims().to_vec(), t.dtype()))
                .collect();

            // Fast path: replay cached IR CUDA graph.
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.last_used = next_stamp();
                for ((_, dst), (_, src)) in entry.input_bufs.iter().zip(sorted.iter()) {
                    copy_tensor_inplace(dst, src)?;
                }
                entry
                    .graph
                    .0
                    .launch()
                    .map_err(|e| anyhow!("ir cuda_graph launch failed: {e}"))?;
                return detach(&entry.output_bufs);
            }

            // Allocate fixed-address GPU staging buffers for inputs.
            let mut input_bufs: Vec<(String, Tensor)> = Vec::with_capacity(sorted.len());
            let mut buf_map: HashMap<String, Tensor> = HashMap::with_capacity(sorted.len());
            for (name, t) in &sorted {
                let buf = t.contiguous()?.copy()?;
                buf_map.insert(name.clone(), buf.clone());
                input_bufs.push((name.clone(), buf));
            }

            let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();

            // 1. Eager warmup pass (populates Candle H2D param cache & cuBLAS workspaces).
            let warmup_outs = run_fn(buf_map.clone())?;

            let stream = cuda_dev.cuda_stream();
            if let Err(e) = stream.synchronize() {
                self.disabled_reason = Some(format!("pre-capture sync failed: {e}"));
                return Ok(warmup_outs);
            }

            // 2. Capture pass.
            let recording = super::capture_guard();
            if let Err(e) = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
                tracing::debug!("IR CUDA graph begin_capture skipped (default stream or unsupported): {e}");
                self.disabled_reason = Some(format!("begin_capture failed: {e}"));
                return Ok(warmup_outs);
            }

            let cap_res = run_fn(buf_map);
            let end_res = finish_capture(&stream, sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
            drop(recording);

            match (cap_res, end_res) {
                (Ok(output_bufs), Ok(Some(graph))) => {
                    tracing::info!(
                        "Captured CUDA graph for ATen IR ({} inputs, {} outputs)",
                        input_bufs.len(),
                        output_bufs.len()
                    );
                    // Bounded like the decode graphs: every image size and
                    // audio length is a signature of its own.
                    while self.entries.len() >= max_cached_graphs() {
                        let Some(oldest) = self.entries.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| k.clone()) else {
                            break;
                        };
                        let _ = stream.synchronize();
                        self.entries.remove(&oldest);
                        trim_graph_memory(device);
                    }
                    self.entries.insert(
                        key,
                        CapturedIrGraph { graph: SendCudaGraph(graph), input_bufs, output_bufs, last_used: next_stamp() },
                    );
                    // Pure functional IR graph: warmup already produced the
                    // exact outputs. One may be a view of an input buffer.
                    detach(&warmup_outs)
                }
                (Err(e), _) => {
                    tracing::debug!("IR CUDA graph capture skipped (host-syncing op): {e}");
                    self.disabled_reason = Some(format!("capture failed: {e}"));
                    Ok(warmup_outs)
                }
                (_, Err(e)) => {
                    tracing::debug!("IR CUDA graph end_capture failed: {e}");
                    self.disabled_reason = Some(format!("end_capture failed: {e}"));
                    Ok(warmup_outs)
                }
                (_, Ok(None)) => {
                    self.disabled_reason = Some("empty graph".to_string());
                    Ok(warmup_outs)
                }
            }
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    pub(crate) fn trim_graph_memory(_device: &candle_core::Device) {}

    use super::*;
    use std::collections::HashMap;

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
            F: FnMut(&Tensor, &Tensor, &PagedStep, Option<&Tensor>) -> Result<Tensor>,
        {
            Err(anyhow::anyhow!("CUDA graphs require the `cuda` feature"))
        }
    }

    #[derive(Default)]
    pub(crate) struct SegmentGraphCache;

    impl SegmentGraphCache {
        pub(crate) fn is_disabled(&self) -> bool {
            true
        }
        pub(crate) fn reap_disabled(&mut self, _device: &Device) {}
        #[allow(dead_code)]
        pub(crate) fn disable(&mut self, _reason: String) {}
        pub(crate) fn clear(&mut self) {}
        pub(crate) fn should_capture(&mut self, _host: &DecodeStepHostInputs) -> bool {
            false
        }
        pub(crate) fn prepare_step(
            &mut self,
            _device: &Device,
            _host: &DecodeStepHostInputs,
        ) -> Result<()> {
            Err(anyhow::anyhow!("CUDA graphs require the `cuda` feature"))
        }
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn run_or_capture_segment<F>(
            &mut self,
            _device: &Device,
            _host: &DecodeStepHostInputs,
            _pool_gen: u64,
            _seg_idx: usize,
            _live_ins: &[(String, Tensor)],
            _live_out_names: &[String],
            _run_segment: F,
        ) -> Result<Vec<(String, Tensor)>>
        where
            F: FnMut(
                &[(String, Tensor)],
                &Tensor,
                &Tensor,
                &PagedStep,
                Option<&Tensor>,
            ) -> Result<Vec<(String, Tensor)>>,
        {
            Err(anyhow::anyhow!("CUDA graphs require the `cuda` feature"))
        }
    }

    #[derive(Default)]
    pub(crate) struct IrGraphCache;

    impl IrGraphCache {
        pub(crate) fn run_or_capture<F>(
            &mut self,
            _device: &Device,
            inputs: HashMap<String, Tensor>,
            mut run_fn: F,
        ) -> Result<Vec<Tensor>>
        where
            F: FnMut(HashMap<String, Tensor>) -> Result<Vec<Tensor>>,
        {
            run_fn(inputs)
        }
    }
}

pub(crate) use imp::{trim_graph_memory, DecodeGraphCache, IrGraphCache, SegmentGraphCache};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::HiddenAct;

    #[test]
    fn partition_segments_splits_around_barrier_op() {
        let mut g = ComputeGraph::new();
        g.add_op(Operator::Embed {
            input_ids: "input_ids".into(),
            weight: "w_emb".into(),
            output: "h0".into(),
        });
        for i in 0..5 {
            g.add_op(Operator::RMSNorm {
                input: format!("h{i}"),
                weight: format!("w_n{i}"),
                eps: 1e-6,
                output: format!("h{}", i + 1),
            });
        }
        // MoE (barrier only when the backend marks it host-grouped)
        g.add_op(Operator::MoE {
            input: "h5".into(),
            router_weight: "r".into(),
            experts: vec![],
            packed_experts: None,
            shared_expert: None,
            shared_expert_gate: None,
            top_k: 2,
            norm_topk_prob: true,
            act: HiddenAct::SiLU,
            output: "h6".into(),
        });
        for i in 6..10 {
            g.add_op(Operator::RMSNorm {
                input: format!("h{i}"),
                weight: format!("w_n{i}"),
                eps: 1e-6,
                output: if i == 9 { "logits".into() } else { format!("h{}", i + 1) },
            });
        }

        // Fused (device-resident) MoE captures with its neighbours...
        let all = partition_graph_segments(&g, true, true, &[]);
        assert_eq!(all.len(), 1);
        // ...a host-grouping MoE (backend residency verdict false) is a barrier.
        let mut op_ok = vec![true; g.ops.len()];
        op_ok[6] = false;
        let segs = partition_graph_segments(&g, true, true, &op_ok);
        assert_eq!(segs.len(), 3);
        assert!(matches!(segs[0], ExecSegment::CaptureSafe { start_op: 0, end_op: 6, .. }));
        assert!(matches!(segs[1], ExecSegment::Eager { op_idx: 6 }));
        match &segs[2] {
            ExecSegment::CaptureSafe { start_op, end_op, live_ins, live_outs, .. } => {
                assert_eq!((*start_op, *end_op), (7, 11));
                assert_eq!(live_ins, &vec!["h6".to_string()]);
                assert_eq!(live_outs, &vec!["logits".to_string()]);
            }
            other => panic!("expected CaptureSafe segment, got {other:?}"),
        }
    }

    /// Step buffers and graphs of the step shapes used last stay; the rest goes.
    #[cfg(feature = "cuda")]
    #[test]
    fn segment_cache_keeps_a_bounded_number_of_step_shapes() -> Result<()> {
        let Ok(dev) = open_cuda(0) else { return Ok(()) };
        let mut cache = SegmentGraphCache::default();
        let host = |blocks: usize| {
            let before = (blocks - 1) * PAGED_BLOCK_SIZE;
            DecodeStepHostInputs::build(&[1], &[(0..blocks as u32).collect()], &[before], Vec::new())
        };
        for blocks in [4, 8, 16, 32, 64, 128, 256] {
            cache.prepare_step(&dev, &host(4)?)?; // in constant use
            cache.prepare_step(&dev, &host(blocks)?)?;
            assert!(cache.step_shapes().len() <= 4, "{:?}", cache.step_shapes());
        }
        assert!(cache.step_shapes().contains(&(1, 4)) && cache.step_shapes().contains(&(1, 256)), "{:?}", cache.step_shapes());
        Ok(())
    }
}
