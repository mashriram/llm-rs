use std::path::Path;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use anyhow::{Result, anyhow, bail, Context};
use candle_core::{Device, Tensor, DType};
use candle_core::quantized::QMatMul;
use parking_lot::Mutex;

use crate::types::*;
use crate::backend::LlmBackend;
use crate::model::arch::{Arch, RopeOrder};
use crate::model::config::parse_config;
use crate::model::rope::{RopeScaling, RopeTable};
use crate::sampler::sample_logits;
use crate::graph::{ComputeGraph, IrCheck, Precision, Operator, scan_tensors, build_graph, map_gguf_name};
use crate::backends::vision::VisionEncoder;
use crate::backends::attention::{RmsNorm, RawKvCache, repeat_kv, rms_norm_no_scale};
use crate::backends::weights::{ExecContext, WeightStore, meta_u32, meta_u32_arch, meta_f32_arch, find_meta_key};
use crate::backends::audio::AudioEncoder;
use crate::backends::flash_paged;

mod adapters;
mod derived;
mod diagnostics;
mod dtype;
mod experts;
mod forward;
mod ir;
mod kv_budget;
mod kv_center;
mod load;
mod model_files;
mod residency;
mod vulkan;
mod vulkan_resident;

use diagnostics::{log_weight_placement, profile_operator_category};
use dtype::{is_float_dtype, native_half_dtype, probe_bf16_matmul};
use kv_budget::auto_kv_dtype;
use model_files::{find_eos_in_gguf_tokens, find_eos_in_hf_tokenizer_files, silent_wav_16k};
pub use model_files::find_mmproj_path;
use vulkan::matmul_groups;
use crate::backends::kv_cache::{
    dequantize, generate_hadamard_orthogonal, quantize, rebuild_history, update_block_tensor, BlockData, KvHistory,
};

pub struct CandleBackend {
    /// Full-precision weights (safetensors path; loaded directly onto device)
    weights: HashMap<String, Tensor>,
    /// Names of dense `weights` entries that `load_weights` already
    /// transposed to `[in_features, out_features]` and made contiguous, so
    /// the `Operator::MatMul` forward-pass branch knows to skip its own
    /// transpose for exactly these and only these. Deliberately NOT a
    /// shape-based check ("does this tensor's `dim(1)` already look
    /// transposed?") - that heuristic is ambiguous for square weights
    /// (`q_proj`/`o_proj`, hidden_size == hidden_size have the same `dim(1)`
    /// value transposed or not) and was confirmed, on real CUDA hardware, to
    /// silently re-transpose (undo) exactly those square weights.
    pretransposed_matmul_weights: std::collections::HashSet<String>,
    /// Sibling matmuls that run as one GEMM, by leader op index.
    merged_matmuls: HashMap<usize, load::merge::MergedMatmul>,
    /// 4-bit linear layers in their checkpoint's own groups (AWQ, GPTQ, MLX).
    group_q4: HashMap<String, llm_kernel::group_q4::GroupQ4>,
    /// Quantized GGUF weights kept on CPU; dequantized lazily
    quantized_weights: HashMap<String, candle_core::quantized::QTensor>,
    /// Embedding tables read in place from the mapped GGUF file.
    host_tables: HashMap<String, crate::loader::gguf_map::HostTable>,
    /// During a load: the word table whose device copy is the output layer's.
    tied_table: Option<String>,
    /// Dequantization cache: embed/norm weights stored as f32 to avoid f16 overflow
    deq_cache: Mutex<HashMap<String, Tensor>>,
    /// Running GPU bytes used by deq_cache
    gpu_cache_bytes: std::sync::atomic::AtomicU64,
    /// GPU VRAM budget for weight cache (bytes); set at load time
    gpu_cache_budget: u64,
    /// Tensor-parallel ranks (this one included) on this physical device;
    /// free-memory budgets are divided by it. 1 without tensor parallelism.
    device_share: usize,
    graph: Option<ComputeGraph>,
    meta: Option<ModelMeta>,
    kv_cache: Option<Mutex<RawKvCache>>,
    kv_config: KvCacheConfig,
    /// Empty when no EOS token id could be determined from model metadata/
    /// config or a best-effort tokenizer lookup — see `LlmBackend::
    /// eos_token_id`'s doc comment for why this must not silently default to
    /// Llama's `2`. Can hold more than one real id (real HF checkpoints
    /// commonly declare `eos_token_id` as a list - see `LlmBackend::
    /// eos_token_ids`'s doc comment).
    eos_token_ids: Vec<u32>,
    /// Primary compute device (CUDA or CPU)
    device: Device,
    /// Compute dtype: F32 on CPU (prevents f16 overflow), F16 on CUDA.
    compute_dtype: DType,
    /// Media encoders load lazily onto the device on the first request that
    /// carries that media type (text-only serving never pays their memory).
    /// Their embedding counts are measured at load by a host-side probe.
    vision_encoder: Mutex<Option<std::sync::Arc<VisionEncoder>>>,
    audio_encoder: Mutex<Option<std::sync::Arc<AudioEncoder>>>,
    /// Where to load each encoder from (set when its load-time probe passed).
    vision_src: Option<std::path::PathBuf>,
    /// The vision encoder's load-time check, when it runs beside the load.
    vision_probe: Option<std::thread::JoinHandle<Result<ImageSizing>>>,
    audio_src: Option<std::path::PathBuf>,
    gpu_kv_cache: Mutex<HashMap<(usize, BlockId), BlockData>>,
    /// Per-(sequence, source-layer) cache of the already-repeated/transposed/
    /// contiguous full K/V history, so a decode step only needs to append its
    /// one new token instead of rebuilding the entire past from block storage
    /// every time (see `rebuild_kv_history_from_blocks`'s doc comment for
    /// why this matters). Keyed by `src_layer` (not `layer_idx`) so KV-shared
    /// layers (e.g. Gemma's local/global sharing) reuse the same entry the
    /// owning layer already populated in the same forward_pass call, instead
    /// of redundantly caching identical data per sharing layer. Always holds
    /// the un-windowed length - sliding-window trimming happens on a local
    /// view at use time, never persisted here. Covers quantized (Q8/Q4,
    /// Hadamard-rotated) KV too - the new chunk goes through the same
    /// quantize-then-dequantize round trip the block store applies, so the
    /// cache stays bit-identical to reading the same chunk back from
    /// `gpu_kv_cache` (see the call site's `is_quantized` branch).
    kv_history_cache: Mutex<HashMap<(SeqId, usize), KvHistory>>,
    /// Paged KV pools (`[blocks, PAGE, n_kv, head_dim]`) per source layer,
    /// used when `use_paged_kv` (CUDA; activation-dtype, int8 or 4-bit pages). See `flash_paged`.
    paged_kv_pools: Mutex<HashMap<usize, flash_paged::PagedPool>>,
    /// What compressed pages leave out of the keys, per layer (see `kv_center`).
    key_centers: Mutex<kv_center::KeyCenters>,
    /// Source layers that own a KV pool: the `layer_idx` of every attention
    /// op (KV-shared layers resolved to their source). SSM/recurrent layers
    /// have no KV and get no pool.
    kv_layers: Vec<usize>,
    /// Masks that a traced model computes from its tokens, by layer.
    token_masks: HashMap<usize, crate::graph::TokenMask>,
    /// Generation counter bumped whenever any paged KV pool is reallocated, so
    /// captured CUDA graphs never reference freed pool addresses.
    paged_kv_pool_gen: std::sync::atomic::AtomicU64,
    use_paged_kv: bool,
    /// Set while the load-time KV probe runs.
    kv_probe: bool,
    /// Weights came from a GGUF file (llama.cpp converter conventions).
    weights_from_gguf: bool,
    /// True when this model's decode graph is capture-safe as a single whole CUDA graph.
    cuda_graph_eligible: bool,
    /// Piecewise CUDA-graph execution plan when the graph contains barrier ops
    /// (e.g. `MoE`, CPU-offloaded `PleInput`/`Embed`) around capture-safe regions.
    cuda_graph_segments: Vec<crate::backends::cuda_graph::ExecSegment>,
    /// True if the loaded graph contains any `Mamba2` or `GatedDeltaNet` op.
    has_ssm_ops: bool,
    /// Captured whole-graph CUDA decode graphs keyed by `(batch_size, max_blocks_bucket)`.
    decode_graphs: Mutex<crate::backends::cuda_graph::DecodeGraphCache>,
    /// Captured piecewise CUDA decode graphs for hybrid MoE / CPU-embed models.
    segment_graphs: Mutex<crate::backends::cuda_graph::SegmentGraphCache>,
    /// Captured CUDA graphs for generic ATen IR execution (`execute_ir_graph`).
    ir_graphs: Mutex<crate::backends::cuda_graph::IrGraphCache>,
    /// Precomputed per-op eviction lists for the loaded graph.
    evict_plan: Mutex<std::sync::Arc<Vec<Vec<String>>>>,
    /// Pre-resolved `QMatMul` per graph op index — avoids locking `qmatmul_cache`
    /// and hashing weight-name strings ~168 times on every decode token.
    compiled_qmatmul: Mutex<std::sync::Arc<Vec<Option<candle_core::quantized::QMatMul>>>>,
    /// Prepared RMSNorm weights keyed by (name, activation dtype, +1 offset).
    norm_w_cache: Mutex<HashMap<(String, DType, bool), Tensor>>,
    /// Dtype dense (unquantized) matmuls run in: BF16 where the device
    /// executes BF16 GEMMs correctly (probed at load - same exponent range as
    /// F32, so no F16-style overflow, half the bandwidth, tensor cores), else
    /// F32. Results are returned in F32 either way.
    matmul_dtype: DType,
    explicit_dequantize: bool,
    use_vram_embeddings: bool,
    custom_mmproj_path: Option<std::path::PathBuf>,
    qmatmul_cache: Mutex<HashMap<String, QMatMul>>,
    /// Stacked `[E, out, in]` expert tensors the fused CUDA MoE kernel cannot
    /// run (host-resident after placement, Metal, unsupported formats), split
    /// once at load into per-expert matrices on their own device.
    moe_split_experts: HashMap<String, Vec<QMatMul>>,
    /// How MoE layers execute, decided at load (`prepare_moe_experts`).
    moe_opts: crate::backends::moe::MoeExecOpts,
    /// quant-performance-plan.md Phase 1.3: `apply_rope`/`apply_rope_q`
    /// rebuilt the `inv_freq` table (`1/theta^(2i/head_dim)`) from a fresh
    /// host `Vec<f32>` + device upload on EVERY call - i.e. every layer,
    /// every prefill/decode step - even though it depends only on
    /// `(head_dim, rope_theta)`, both fixed per-layer architecture
    /// constants that never change across a generation. Measured via
    /// `LLM_PROFILE_STEP=1`: `rope` was consistently one of the largest
    /// op-loop categories despite being, mathematically, cheap elementwise
    /// work - the repeated host-alloc + device-upload was the leading
    /// suspect. Model-agnostic and hardware-agnostic by construction: the
    /// cache key is purely `(head_dim, rope_theta)` (derived from the
    /// loaded model's own architecture, the same for every model/backend),
    /// never anything request- or hardware-specific, so this changes
    /// nothing about which models load or which device executes - it only
    /// avoids recomputing an architecture-constant tensor that was already
    /// being redundantly rebuilt.
    inv_freq_cache: Mutex<HashMap<(usize, u32), Tensor>>,
    /// Same class of bug/fix as `inv_freq_cache`, found while auditing KV-
    /// cache quantization specifically: `generate_hadamard_orthogonal(d)`
    /// (the rotation matrix applied to Q/K/V before Q8/Q4 KV quantization,
    /// so quantization error is spread evenly across dimensions rather than
    /// concentrated on a few large-magnitude ones) is a pure function of
    /// `head_dim` - an architecture constant - but was rebuilt (host
    /// `Vec<f32>` construction + fresh device tensor upload) on every single
    /// `PagedAttention` call when quantized KV is active. Cached the same
    /// way, keyed by `(head_dim, dtype)` since the tensor is cast to the
    /// caller's compute dtype before being cached.
    hadamard_cache: Mutex<HashMap<(usize, DType), Tensor>>,
    // Keyed by `(num_tokens, total_seq_len, window, dtype)` - `window` must
    // be part of the key (not just derived from `seq_len_before`, which
    // isn't part of the key at all): two calls can share `(num_tokens,
    // total_seq_len)` while meaning different masks if one passes a sliding
    // window and the other doesn't, or passes a different window length.
    causal_mask_cache: Mutex<HashMap<(usize, usize, Option<usize>, DType), Tensor>>,
    /// Partial RoPE dimension (`rope.dimension_count` in GGUF, or
    /// `partial_rotary_factor * head_dim` in HF). `None` = full `head_dim`.
    rope_dim: Option<usize>,
    /// `true` for HuggingFace SafeTensors (NeoX / half-split RoPE), `false` for GGUF (interleaved RoPE).
    use_neox_rope: bool,
    /// Rotary positions with row and column axes for image tokens.
    mrope: Option<crate::backends::attention::Mrope>,
    /// Rotations of a stretched context by `(rotated dims, theta bits)`;
    /// without an entry they follow from theta alone.
    rope_tables: HashMap<(usize, u32), RopeTable>,
    /// Attention scores are squashed to this magnitude (Gemma 2).
    attn_softcap: Option<f32>,
    /// What the loaded file's architecture computes; `None` when a traced
    /// graph says so instead.
    arch: Option<&'static Arch>,
    /// Images of the sequences in the KV cache (only kept with `mrope`).
    image_grids: Mutex<HashMap<SeqId, Vec<crate::backends::attention::ImageGrid>>>,
    /// Fixed-address GPU state pools for `Mamba2` and `GatedDeltaNet` layers
    /// (indexed by sequence slot, 100% CUDA-graph capture-safe).
    ssm_pool: Mutex<crate::backends::ssm_pool::SsmStatePool>,
    /// Optional Vulkan/WGSL compute context (`llm-kernel::VulkanContext`) for
    /// portable GPU execution on AMD, Intel, Qualcomm, and NVIDIA Vulkan ICDs.
    vulkan: Option<std::sync::Arc<llm_kernel::VulkanContext>>,
    vk_choice: VkChoice,
    /// Whole-step Vulkan program, when the graph compiles to one (decided
    /// once at load; `None` keeps per-op execution).
    vk_resident: Option<Mutex<vulkan_resident::Resident>>,
    /// Whether sequences may start on another sequence's KV blocks
    /// (decided at load by `plan_execution`).
    prefix_reuse: bool,
    /// CUDA device ordinal for multi-GPU / tensor-parallel serving (default: 0).
    cuda_device_id: usize,
    /// Tensor-parallel process group this backend is one rank of.
    tp: Option<std::sync::Arc<dyn crate::tp::Collective>>,
    /// This rank's weight split (built during load when `tp` is set).
    tp_plan: Option<crate::tp::ShardPlan>,
    /// Loaded fine-tuning adapters, selected per sequence.
    adapters: parking_lot::RwLock<HashMap<crate::adapter::AdapterId, std::sync::Arc<crate::adapter::Adapter>>>,
}

impl Drop for CandleBackend {
    fn drop(&mut self) {
        // Destroy captured CUDA graphs BEFORE `self.device` (CudaContext/Stream)
        // and weight/KV-pool tensors are dropped.
        self.decode_graphs.lock().clear();
        self.segment_graphs.lock().clear();
        *self.ir_graphs.lock() = crate::backends::cuda_graph::IrGraphCache::default();
        crate::backends::cuda_graph::close_later(&self.device);
    }
}

impl CandleBackend {
    /// Whether an attention has scores that only the formulation in tensor
    /// operations computes.
    fn has_special_scores(&self, meta: &ModelMeta) -> bool {
        self.attn_softcap.is_some() || meta.has_special_scores()
    }

    pub fn new() -> Self {
        let explicit_dequantize = crate::profile::env_flag("LLM_EXPLICIT_DEQUANTIZE");
        let use_vram_embeddings = crate::profile::env_flag("LLM_USE_VRAM_EMBEDDINGS");
        let cpu_cores = crate::profile::HardwareProfile::get().cpu_cores;
        if cpu_cores > 0 && std::env::var("RAYON_NUM_THREADS").is_err() {
            std::env::set_var("RAYON_NUM_THREADS", cpu_cores.to_string());
        }
        Self {
            weights: HashMap::new(),
            pretransposed_matmul_weights: std::collections::HashSet::new(),
            merged_matmuls: HashMap::new(),
            group_q4: HashMap::new(),
            quantized_weights: HashMap::new(),
            host_tables: HashMap::new(),
            tied_table: None,
            deq_cache: Mutex::new(HashMap::new()),
            gpu_cache_bytes: std::sync::atomic::AtomicU64::new(0),
            gpu_cache_budget: 0,
            device_share: 1,
            graph: None,
            meta: None,
            kv_cache: None,
            kv_config: KvCacheConfig {
                n_layers: 32,
                n_kv_heads: 32,
                head_dim: 128,
                block_size: 16,
                dtype: match std::env::var("LLM_KV_DTYPE").as_deref() {
                    Ok("q8") | Ok("Q8") => KvDtype::Q8,
                    Ok("q4") | Ok("Q4") => KvDtype::Q4,
                    _ => KvDtype::F16,
                },
            },
            eos_token_ids: Vec::new(),
            device: Device::Cpu,
            // F32 on CPU prevents f16 accumulation overflow in matmul;
            // updated to F16 when CUDA device is selected at load time.
            compute_dtype: DType::F32,
            vision_encoder: Mutex::new(None),
            audio_encoder: Mutex::new(None),
            vision_src: None,
            vision_probe: None,
            audio_src: None,
            gpu_kv_cache: Mutex::new(HashMap::new()),
            kv_history_cache: Mutex::new(HashMap::new()),
            paged_kv_pools: Mutex::new(HashMap::new()),
            key_centers: Mutex::default(),
            kv_layers: Vec::new(),
            token_masks: HashMap::new(),
            paged_kv_pool_gen: std::sync::atomic::AtomicU64::new(0),
            use_paged_kv: false,
            kv_probe: false,
            weights_from_gguf: false,
            cuda_graph_eligible: false,
            cuda_graph_segments: Vec::new(),
            has_ssm_ops: false,
            decode_graphs: Mutex::new(crate::backends::cuda_graph::DecodeGraphCache::default()),
            segment_graphs: Mutex::new(crate::backends::cuda_graph::SegmentGraphCache::default()),
            ir_graphs: Mutex::new(crate::backends::cuda_graph::IrGraphCache::default()),
            evict_plan: Mutex::new(std::sync::Arc::new(Vec::new())),
            compiled_qmatmul: Mutex::new(std::sync::Arc::new(Vec::new())),
            norm_w_cache: Mutex::new(HashMap::new()),
            matmul_dtype: DType::F32,
            explicit_dequantize,
            use_vram_embeddings,
            custom_mmproj_path: None,
            qmatmul_cache: Mutex::new(HashMap::new()),
            moe_split_experts: HashMap::new(),
            moe_opts: Default::default(),
            inv_freq_cache: Mutex::new(HashMap::new()),
            hadamard_cache: Mutex::new(HashMap::new()),
            causal_mask_cache: Mutex::new(HashMap::new()),
            rope_dim: None,
            use_neox_rope: false,
            mrope: None,
            rope_tables: HashMap::new(),
            attn_softcap: None,
            arch: None,
            image_grids: Mutex::new(HashMap::new()),
            ssm_pool: Mutex::new(crate::backends::ssm_pool::SsmStatePool::new()),
            vulkan: None,
            vk_choice: VkChoice::Auto,
            vk_resident: None,
            prefix_reuse: false,
            cuda_device_id: 0,
            tp: None,
            tp_plan: None,
            adapters: parking_lot::RwLock::new(HashMap::new()),
        }
    }

    /// Select the CUDA GPU ordinal this backend will bind to (used by multi-GPU TP ranks).
    pub fn set_cuda_device_id(&mut self, device_id: usize) {
        self.cuda_device_id = device_id;
    }

    /// Make this backend one rank of a tensor-parallel group. Must be called
    /// before `load_weights`: the rank then loads only its weight shards.
    pub fn set_tensor_parallel(&mut self, comm: std::sync::Arc<dyn crate::tp::Collective>) {
        self.tp = (comm.world_size() > 1).then_some(comm);
    }

    /// The shard plan for the given checkpoint names, when tensor parallel.
    pub(super) fn make_tp_plan(&self, names: Vec<String>, n_heads: usize, n_kv_heads: usize) -> Result<Option<crate::tp::ShardPlan>> {
        let Some(tp) = &self.tp else { return Ok(None) };
        let plan = crate::tp::ShardPlan::new(&names, n_heads, n_kv_heads, tp.rank(), tp.world_size())?;
        println!(
            "  [tp] rank {}/{}: {} of {} query heads, {} of {} KV heads per rank",
            tp.rank(), tp.world_size(), plan.local_heads, plan.n_heads, plan.local_kv_heads, plan.n_kv_heads
        );
        Ok(Some(plan))
    }

    /// Construct a backend bound to a `llm_kernel::VulkanContext` for portable
    /// Vulkan/WGSL GPU compute (`VulkanBackend` delegates here).
    pub fn new_vulkan(vk: std::sync::Arc<llm_kernel::VulkanContext>) -> Self {
        let mut s = Self::new();
        s.vulkan = Some(vk);
        s.vk_choice = VkChoice::Asked;
        s
    }

    /// Set an explicit custom mmproj path for vision/audio encoders.
    pub fn set_mmproj_path(&mut self, path: std::path::PathBuf) {
        self.custom_mmproj_path = Some(path);
    }

    fn get_weight(&self, name: &str, local_cache: &mut HashMap<String, Tensor>) -> Result<Tensor> {
        let store = WeightStore {
            weights: &self.weights,
            deq_cache: &self.deq_cache,
            quantized_weights: &self.quantized_weights,
            host_tables: &self.host_tables,
            gpu_cache_bytes: &self.gpu_cache_bytes,
            gpu_cache_budget: self.gpu_cache_budget,
            explicit_dequantize: self.explicit_dequantize,
            device: &self.device,
        };
        store.get(name, local_cache)
    }
}

/// Who decided about the Vulkan device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VkChoice {
    /// The hardware profile; the CPU is used instead when it is faster.
    Auto,
    /// The caller or `LLM_FORCE_VULKAN`: used for whatever it can do.
    Asked,
    /// Found slower than the CPU for this model.
    Declined,
}

/// State-pool key offset for SSM primitives mapped from ATen IR, so their
/// pools never share keys with builder ops keyed by layer index.
const SSM_PRIMITIVE_STATE_BASE: usize = 1 << 20;

impl LlmBackend for CandleBackend {
    fn load_weights(&mut self, path: &Path) -> Result<ModelMeta> {
        self.load_model(path)
    }

    fn forward_pass(&self, batch: &BatchInput) -> Result<BatchOutput> {
        // The Vulkan device program keeps its own KV pages and has only base
        // weights. A sequence must stay on one side for life, so a batch that
        // mixes base and adapted sequences runs as one step for each.
        let adapted = |i: &usize| batch.adapters.get(*i).is_some_and(|m| !m.is_empty());
        let n = batch.seq_ids.len();
        let mixed = (0..n).any(|i| adapted(&i)) && !(0..n).all(|i| adapted(&i));
        if self.vk_resident.is_none() || !mixed || batch.cu_seqlens.len() != n + 1 {
            return self.run_step(batch);
        }
        let (with, without): (Vec<usize>, Vec<usize>) = (0..n).partition(adapted);
        let outputs = batch.output_rows();
        let mut next_tokens = vec![0; outputs.len()];
        let mut logits: Option<Vec<Vec<f32>>> = None;
        for rows in [with, without] {
            let out = self.run_step(&batch.select(&rows))?;
            let at: Vec<usize> = (0..outputs.len()).filter(|&r| rows.contains(&outputs[r].0)).collect();
            for (&i, t) in at.iter().zip(out.next_tokens) {
                next_tokens[i] = t;
            }
            if let Some(l) = out.logits {
                let all = logits.get_or_insert_with(|| vec![Vec::new(); outputs.len()]);
                for (&i, row) in at.iter().zip(l) {
                    all[i] = row;
                }
            }
        }
        Ok(BatchOutput { seq_ids: batch.seq_ids.clone(), next_tokens, logits })
    }

    fn name(&self) -> &str {
        match self.device {
            Device::Cpu => "candle-cpu",
            Device::Cuda(_) => "candle-cuda",
            Device::Metal(_) => "candle-metal",
        }
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_ids.first().copied()
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_ids.clone()
    }

    fn max_running_sequences(&self) -> Option<usize> {
        if !self.has_ssm_ops {
            return None;
        }
        let pool = self.ssm_pool.lock();
        let per_slot = pool.bytes_per_slot();
        if per_slot == 0 {
            return None; // pools not created yet: first batch sizes them
        }
        // Ranks sharing the device each get their part of it (all ranks have
        // loaded by the time requests are admitted).
        let free = match crate::profile::device_free_bytes(&self.device) {
            Some(f) => f as usize / self.device_share.max(1),
            None => return None,
        };
        // Reserve for activations (one bounded prefill chunk + logits), CUDA
        // graph buffers and KV growth. LLM_VRAM_RESERVE_MB overrides.
        let reserve = std::env::var("LLM_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or(1usize << 30);
        let active = pool.active();
        if free <= reserve {
            // No headroom: keep what is running, admit nothing new until
            // memory frees up (requests wait in the queue).
            return Some(active.max(1));
        }
        // Existing free slots cost no state memory. Growing to C slots
        // allocates the whole new pool while the old one is still alive, so
        // the new pool must fit in the headroom on its own.
        let growable_to = (free - reserve) / per_slot;
        let max_slots = if growable_to > pool.capacity() { growable_to } else { pool.capacity() };
        Some(max_slots.saturating_sub(1).max(active).max(1)) // slot 0 is scratch
    }

    fn release_cached_memory(&self) {
        // Everything here is reclaimable without losing request state.
        let _ = self.device.synchronize();
        // Measured: eager decode sustains full concurrency where captured
        // graphs (with their per-graph activation memory) ran out. After an
        // out-of-memory step, stop capturing for the rest of this process.
        self.decode_graphs.lock().disable("device ran out of memory during a step".to_string());
        self.segment_graphs.lock().disable("device ran out of memory during a step".to_string());
        drop(self.ssm_pool.lock().take_retired());
        self.causal_mask_cache.lock().clear();
        crate::backends::cuda_graph::trim_graph_memory(&self.device);
    }

    fn supports_prefix_reuse(&self) -> bool {
        self.prefix_reuse
    }

    fn begin_sequence(&self, seq_id: SeqId, cached_tokens: usize) -> Result<()> {
        if cached_tokens > 0 && !self.supports_prefix_reuse() {
            bail!("sequence {seq_id}: this model keeps recurrent state outside the KV blocks; it cannot start on cached blocks");
        }
        self.kv_history_cache.lock().retain(|(sid, _), _| *sid != seq_id);
        self.free_unused_buffers();
        let kv_cache = self.kv_cache.as_ref().ok_or_else(|| anyhow!("KV cache not initialized"))?;
        kv_cache.lock().set_seq_len(seq_id, cached_tokens);
        Ok(())
    }

    fn supports_rewind(&self) -> bool {
        self.prefix_reuse
    }

    fn rewind(&self, seq_id: SeqId, tokens: usize) -> Result<()> {
        if !self.prefix_reuse {
            bail!("sequence {seq_id}: this model keeps recurrent state, which cannot be taken back");
        }
        let kv_cache = self.kv_cache.as_ref().ok_or_else(|| anyhow!("KV cache not initialized"))?;
        let mut kv_cache = kv_cache.lock();
        let len = kv_cache.get_seq_len(seq_id);
        if tokens > len {
            bail!("sequence {seq_id} has {len} tokens and cannot go back to {tokens}");
        }
        kv_cache.set_seq_len(seq_id, tokens);
        for ((seq, _), history) in self.kv_history_cache.lock().iter_mut() {
            if *seq == seq_id {
                history.truncate(tokens);
            }
        }
        Ok(())
    }

    fn supports_adapters(&self) -> bool {
        true
    }

    fn load_adapter(&self, id: crate::adapter::AdapterId, path: &Path) -> Result<()> {
        self.load_adapter_impl(id, path)
    }

    fn check_adapters(&self, mix: &crate::adapter::AdapterMix) -> Result<()> {
        self.check_adapters_impl(mix)
    }

    fn unload_adapter(&self, id: crate::adapter::AdapterId) {
        self.unload_adapter_impl(id)
    }

    fn release_blocks(&self, blocks: &[BlockId]) {
        let mut cache = self.gpu_kv_cache.lock();
        for layer_idx in 0..self.kv_config.n_layers {
            for &block_id in blocks {
                cache.remove(&(layer_idx, block_id));
            }
        }
        drop(cache);
        self.free_unused_buffers();
    }

    fn clear_sequence(&self, seq_id: SeqId) {
        // Must be cleared alongside gpu_kv_cache: if `seq_id` gets reused for
        // a different sequence later, a stale entry here would make the next
        // forward_pass call wrongly believe it can append onto someone else's
        // history instead of rebuilding from scratch.
        self.kv_history_cache.lock().retain(|(sid, _), _| *sid != seq_id);
        self.free_unused_buffers();
        self.ssm_pool.lock().clear_sequence(seq_id);
        self.image_grids.lock().remove(&seq_id);
        // Same reuse hazard for the tracked sequence length itself - a real,
        // confirmed bug (not previously fixed): without this, a reused
        // seq_id's RoPE position offset and KV bookkeeping would start from
        // wherever the PREVIOUS owner of that id left off, not from 0.
        if let Some(kv_cache) = &self.kv_cache {
            kv_cache.lock().remove_seq(seq_id);
        }
    }

    fn set_explicit_dequantize(&mut self, val: bool) {
        self.explicit_dequantize = val;
    }

    fn set_use_vram_embeddings(&mut self, val: bool) {
        self.use_vram_embeddings = val;
    }

    fn sample(&self, logits: &[f32], params: &SampleParams, token_history: &[TokenId]) -> Result<TokenId> {
        // `forward_pass` hands such a row back for exactly this answer.
        if logits.iter().all(|l| l.is_nan()) {
            bail!("the model produced no usable output for this request (every logit is NaN)");
        }
        sample_logits(logits, params, token_history)
    }

    fn kv_cache_config(&self) -> KvCacheConfig {
        self.kv_config
    }

    fn device_memory(&self) -> Option<(u64, u64)> {
        llm_kernel::weight_view::device_memory(&self.device).ok().flatten().map(|m| (m.used, m.reserved))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Tensor, Device};

    /// Regression test: `forward_pass` must reject a batch whose `cu_seqlens`
    /// doesn't match `token_ids`'s actual total length, rather than silently
    /// reshaping to a wrong uniform `(num_seqs, len)` grid (the original bug —
    /// see `let seq_len = batch.token_ids.len() / b_sz` in the pre-fix code,
    /// which either panicked with a candle "shape mismatch in reshape" error
    /// on a genuinely mixed-length batch, or — worse — silently produced a
    /// wrong-but-valid reshape whenever `token_ids.len()` happened to be evenly
    /// divisible by `seq_ids.len()` despite the per-sequence lengths differing).
    /// This validation runs before the compute graph is touched, so it is
    /// exercised here even on a `CandleBackend` with no model loaded.
    #[test]
    fn forward_pass_rejects_cu_seqlens_mismatched_with_token_ids() {
        let backend = CandleBackend::new();

        // Two sequences of DIFFERENT lengths (3 and 5 tokens) packed back to
        // back, exactly as `Scheduler::step` would build them — but with a
        // deliberately wrong `cu_seqlens` last entry to prove the check fires.
        let batch = BatchInput {
            seq_ids: vec![1, 2],
            token_ids: vec![0u32; 8],
            cu_seqlens: vec![0, 3, 7], // wrong: should end at 8
            block_tables: vec![vec![0], vec![1]],
            is_prefill: vec![true, true],
            media: Vec::new(),
            need_logits: Vec::new(),
            sampling: Vec::new(),
            penalty_tokens: Vec::new(),
            guesses: Vec::new(),
            adapters: Vec::new(),
        };

        let err = backend.forward_pass(&batch).expect_err(
            "cu_seqlens whose last entry doesn't match total token count must be a hard error"
        );
        assert!(
            err.to_string().contains("cu_seqlens"),
            "expected a cu_seqlens-related error, got: {err}"
        );
    }

    #[test]
    fn forward_pass_rejects_cu_seqlens_wrong_length() {
        let backend = CandleBackend::new();
        let batch = BatchInput {
            seq_ids: vec![1, 2],
            token_ids: vec![0u32; 8],
            cu_seqlens: vec![0, 8], // wrong: needs 3 entries for 2 sequences
            block_tables: vec![vec![0], vec![1]],
            is_prefill: vec![true, true],
            media: Vec::new(),
            need_logits: Vec::new(),
            sampling: Vec::new(),
            penalty_tokens: Vec::new(),
            guesses: Vec::new(),
            adapters: Vec::new(),
        };
        let err = backend.forward_pass(&batch).expect_err(
            "cu_seqlens with the wrong number of entries must be a hard error"
        );
        assert!(
            err.to_string().contains("cu_seqlens"),
            "expected a cu_seqlens-related error, got: {err}"
        );
    }

    #[test]
    fn execute_ir_graph_runs_serialized_transformer_block() {
        let mut backend = CandleBackend::new();
        let dev = Device::Cpu;
        // Register weights for a mini LayerNorm -> QKV Linear -> SDPA -> Residual block
        backend.weights.insert("ln.weight".into(), Tensor::ones((4,), DType::F32, &dev).unwrap());
        backend.weights.insert("ln.bias".into(), Tensor::zeros((4,), DType::F32, &dev).unwrap());
        backend.weights.insert("proj.weight".into(), Tensor::from_vec(
            vec![
                1.0f32, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
            (4, 4),
            &dev,
        ).unwrap());

        let mut g = ComputeGraph::new();
        g.add_op(Operator::LayerNorm {
            input: "x".into(),
            weight: Some("ln.weight".into()),
            bias: Some("ln.bias".into()),
            output: "x_ln".into(),
            eps: 1e-5,
        });
        g.add_op(Operator::MatMul {
            input: "x_ln".into(),
            weight: "proj.weight".into(),
            bias: None,
            output: "qkv".into(),
        });
        g.add_op(Operator::Reshape {
            input: "qkv".into(),
            shape: vec![1, 2, 2, 2],
            output: "qkv_4d".into(),
        });
        g.add_op(Operator::Permute {
            input: "qkv_4d".into(),
            dims: vec![0, 2, 1, 3],
            output: "qkv_bhld".into(),
        });
        g.add_op(Operator::ScaledDotProductAttention {
            q: "qkv_bhld".into(),
            k: "qkv_bhld".into(),
            v: "qkv_bhld".into(),
            scale: None,
            is_causal: false,
            output: "attn".into(),
        });
        g.add_op(Operator::Permute {
            input: "attn".into(),
            dims: vec![0, 2, 1, 3],
            output: "attn_blhd".into(),
        });
        g.add_op(Operator::Reshape {
            input: "attn_blhd".into(),
            shape: vec![1, 2, 4],
            output: "attn_flat".into(),
        });
        g.add_op(Operator::Add {
            lhs: "x".into(),
            rhs: "attn_flat".into(),
            output: "y".into(),
        });

        let ir = crate::graph::GraphIr {
            version: crate::graph::GRAPH_IR_VERSION,
            model_type: "mini_dit_or_timesfm".into(),
            task: "encoder".into(),
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
            meta: Default::default(),
            graph: g,
        };
        // Round-trip through JSON to verify full serialization bridge
        let json = serde_json::to_string(&ir).unwrap();
        let parsed: crate::graph::GraphIr = serde_json::from_str(&json).unwrap();

        let mut inputs = HashMap::new();
        inputs.insert(
            "x".into(),
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0], (1, 2, 4), &dev).unwrap(),
        );
        let outputs = backend.execute_ir_graph(&parsed, inputs).unwrap();
        let y = &outputs["y"];
        assert_eq!(y.dims(), &[1, 2, 4]);
        let vals: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "non-finite output: {vals:?}");
    }
}
