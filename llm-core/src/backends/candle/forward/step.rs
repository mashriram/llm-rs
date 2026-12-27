//! Context passed to operator executors during one forward step.

use super::super::*;
use crate::backends::multimodal::SeqMedia;
use crate::types::MediaSource;

/// Read-only state of one op-range run within a forward step (shared by
/// every operator in the range).
#[derive(Clone, Copy)]
pub(super) struct Step<'a> {
    pub batch: &'a BatchInput,
    pub meta: &'a ModelMeta,
    pub graph: &'a ComputeGraph,
    /// See [`BatchInput::output_rows`].
    pub outputs: &'a [(usize, u32)],
    pub dev: &'a Device,
    /// Per-op compiled quantized matmul (`None` for non-MatMul ops).
    pub compiled_qmatmul: &'a [Option<QMatMul>],
    /// Vulkan matmul groups: leader op -> follower ops sharing its input.
    pub vk_followers: &'a HashMap<usize, Vec<usize>>,
    /// Dense sibling matmuls that run as one GEMM, by leader op.
    pub merged: &'a HashMap<usize, super::super::load::merge::MergedMatmul>,
    /// Fine-tuning adapters used by this batch, with their rows.
    pub adapters: &'a [super::super::adapters::StepAdapter],
    pub image_seqs: &'a [(usize, &'a [MediaSource])],
    pub audio_seqs: &'a [(usize, &'a [MediaSource])],
    /// Embedding scale to undo on spliced media embeddings (Gemma).
    pub media_pre_divide: Option<f32>,
    pub is_gemma_hf: bool,
    /// Captured decode: per-token positions already on device.
    pub decode_positions: Option<&'a Tensor>,
    /// Captured decode: paged-KV slot mapping for this step.
    pub paged_step: Option<&'a flash_paged::PagedStep>,
    /// Captured decode: per-sequence state slots (SSM layers).
    pub decode_seq_slots: Option<&'a Tensor>,
    /// Sequence lengths before this step (read-only during the step).
    pub kv_cache: &'a RawKvCache,
}

/// Mutable state threaded through the operators of one op-range run.
pub(super) struct RangeState<'a> {
    /// Weights resolved during this step (avoids re-locking the store).
    pub local_cache: &'a mut HashMap<String, Tensor>,
    pub visual_segs: Vec<SeqMedia>,
    /// `(rows, columns)` of every image in `visual_segs`, in the same order.
    pub visual_grids: Vec<Option<(usize, usize)>>,
    pub audio_segs: Vec<SeqMedia>,
    /// Token spans (start, len) of spliced media, for media-aware ops.
    pub media_spans: Vec<(usize, usize)>,
    /// RoPE cos/sin per (head_dim, theta bits) for this step.
    pub cos_sin_step_cache: HashMap<(usize, u32), (Tensor, Tensor)>,
    /// Rotary angles already kept for this step's slots (compressed KV pages).
    pub angles_kept: std::collections::HashSet<(usize, u32)>,
    /// Vulkan matmul results computed by a group leader, keyed by op index.
    pub vk_pending: HashMap<usize, Tensor>,
    /// Finished outputs of a merged matmul's other members, by op index.
    pub merged_pending: HashMap<usize, Tensor>,
}
