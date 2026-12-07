use std::path::Path;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use anyhow::{Result, anyhow, bail, Context};
use candle_core::{Device, Tensor, DType};
use candle_core::quantized::QMatMul;
use parking_lot::Mutex;

use crate::types::*;
use crate::backend::LlmBackend;
use crate::model::config::parse_config;
use crate::sampler::sample_logits;
use crate::graph::{ComputeGraph, Operator, scan_tensors, build_graph, map_gguf_name};
use crate::backends::vision::VisionEncoder;
use crate::backends::attention::{RmsNorm, RawKvCache, repeat_kv, rms_norm_no_scale};
use crate::backends::weights::{ExecContext, WeightStore, meta_u32, meta_u32_agnostic, meta_f32_agnostic, find_meta_key};
use crate::backends::audio::AudioEncoder;
use crate::backends::flash_paged;

mod diagnostics;
mod forward;
mod load;
mod dtype;
mod ir;
mod kv_budget;
mod model_files;
mod vulkan;

use diagnostics::{log_weight_placement, profile_operator_category};
use dtype::{is_float_dtype, native_half_dtype, probe_bf16_matmul};
use kv_budget::auto_kv_wants_q8;
use model_files::{find_eos_in_gguf_tokens, find_eos_in_hf_tokenizer_files, find_mmproj_path, silent_wav_16k};
use vulkan::vulkan_matmul_groups;
use crate::backends::kv_cache::{
    dequantize, generate_hadamard_orthogonal, quantize, rebuild_history, update_block_tensor, BlockData, KvHistory,
};

/// MoE execution thresholds: grouped (permute + per-expert GEMM) from
/// `LLM_MOE_GROUPED_MIN_TOKENS` tokens (default 16, always above the largest
/// CUDA-graph-captured decode batch so captured steps keep the sync-free
/// fused path); host experts upload for segments of `LLM_MOE_UPLOAD_MIN_ROWS`
/// rows or more (default 1: measured on Qwen1.5-MoE Q4_K_S, RTX 2000 Ada,
/// uploading every used host expert gave 29 vs 16 tok/s decode and 64 vs 9
/// tok/s prefill over CPU execution - candle's CPU Q5_0/Q5_1 kernels are scalar).
fn moe_exec_opts() -> crate::backends::moe::MoeExecOpts {
    static V: std::sync::OnceLock<crate::backends::moe::MoeExecOpts> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let graph_max = crate::backends::cuda_graph::max_capture_batch();
        crate::backends::moe::MoeExecOpts {
            grouped_min_tokens: env("LLM_MOE_GROUPED_MIN_TOKENS", 16).max(graph_max + 1),
            upload_min_rows: env("LLM_MOE_UPLOAD_MIN_ROWS", 1).max(1),
        }
    })
}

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
    /// Quantized GGUF weights kept on CPU; dequantized lazily
    quantized_weights: HashMap<String, candle_core::quantized::QTensor>,
    /// Dequantization cache: embed/norm weights stored as f32 to avoid f16 overflow
    deq_cache: Mutex<HashMap<String, Tensor>>,
    /// Running GPU bytes used by deq_cache
    gpu_cache_bytes: std::sync::atomic::AtomicU64,
    /// GPU VRAM budget for weight cache (bytes); set at load time
    gpu_cache_budget: u64,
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
    audio_src: Option<std::path::PathBuf>,
    gpu_kv_cache: Mutex<HashMap<(usize, BlockId), BlockData>>,
    seq_blocks: Mutex<HashMap<SeqId, Vec<BlockId>>>,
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
    /// used when `use_paged_kv` (CUDA; activation-dtype or int8 pages). See `flash_paged`.
    paged_kv_pools: Mutex<HashMap<usize, flash_paged::PagedPool>>,
    /// Source layers that own a KV pool: the `layer_idx` of every attention
    /// op (KV-shared layers resolved to their source). SSM/recurrent layers
    /// have no KV and get no pool.
    kv_layers: Vec<usize>,
    /// Generation counter bumped whenever any paged KV pool is reallocated, so
    /// captured CUDA graphs never reference freed pool addresses.
    paged_kv_pool_gen: std::sync::atomic::AtomicU64,
    use_paged_kv: bool,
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
    /// Static 1-element `1.0f32` GPU tensor for the `down_proj` Q8_1 guard (capture-safe).
    one_f32: Mutex<Option<Tensor>>,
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
    /// Fixed-address GPU state pools for `Mamba2` and `GatedDeltaNet` layers
    /// (indexed by sequence slot, 100% CUDA-graph capture-safe).
    ssm_pool: Mutex<crate::backends::ssm_pool::SsmStatePool>,
    /// Optional Vulkan/WGSL compute context (`llm-kernel::VulkanContext`) for
    /// portable GPU execution on AMD, Intel, Qualcomm, and NVIDIA Vulkan ICDs.
    vulkan: Option<std::sync::Arc<llm_kernel::VulkanContext>>,
    /// CUDA device ordinal for multi-GPU / tensor-parallel serving (default: 0).
    cuda_device_id: usize,
}

impl Drop for CandleBackend {
    fn drop(&mut self) {
        // Destroy captured CUDA graphs BEFORE `self.device` (CudaContext/Stream)
        // and weight/KV-pool tensors are dropped.
        self.decode_graphs.lock().clear();
        self.segment_graphs.lock().clear();
        *self.ir_graphs.lock() = crate::backends::cuda_graph::IrGraphCache::default();
    }
}

impl CandleBackend {
    pub fn new() -> Self {
        let explicit_dequantize = std::env::var("LLM_EXPLICIT_DEQUANTIZE").is_ok();
        let use_vram_embeddings = std::env::var("LLM_USE_VRAM_EMBEDDINGS").is_ok();
        let cpu_cores = crate::profile::HardwareProfile::get().cpu_cores;
        if cpu_cores > 0 && std::env::var("RAYON_NUM_THREADS").is_err() {
            std::env::set_var("RAYON_NUM_THREADS", cpu_cores.to_string());
        }
        Self {
            weights: HashMap::new(),
            pretransposed_matmul_weights: std::collections::HashSet::new(),
            quantized_weights: HashMap::new(),
            deq_cache: Mutex::new(HashMap::new()),
            gpu_cache_bytes: std::sync::atomic::AtomicU64::new(0),
            gpu_cache_budget: 0,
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
            audio_src: None,
            gpu_kv_cache: Mutex::new(HashMap::new()),
            seq_blocks: Mutex::new(HashMap::new()),
            kv_history_cache: Mutex::new(HashMap::new()),
            paged_kv_pools: Mutex::new(HashMap::new()),
            kv_layers: Vec::new(),
            paged_kv_pool_gen: std::sync::atomic::AtomicU64::new(0),
            use_paged_kv: false,
            weights_from_gguf: false,
            cuda_graph_eligible: false,
            cuda_graph_segments: Vec::new(),
            has_ssm_ops: false,
            decode_graphs: Mutex::new(crate::backends::cuda_graph::DecodeGraphCache::default()),
            segment_graphs: Mutex::new(crate::backends::cuda_graph::SegmentGraphCache::default()),
            ir_graphs: Mutex::new(crate::backends::cuda_graph::IrGraphCache::default()),
            one_f32: Mutex::new(None),
            evict_plan: Mutex::new(std::sync::Arc::new(Vec::new())),
            compiled_qmatmul: Mutex::new(std::sync::Arc::new(Vec::new())),
            norm_w_cache: Mutex::new(HashMap::new()),
            matmul_dtype: DType::F32,
            explicit_dequantize,
            use_vram_embeddings,
            custom_mmproj_path: None,
            qmatmul_cache: Mutex::new(HashMap::new()),
            moe_split_experts: HashMap::new(),
            inv_freq_cache: Mutex::new(HashMap::new()),
            hadamard_cache: Mutex::new(HashMap::new()),
            causal_mask_cache: Mutex::new(HashMap::new()),
            rope_dim: None,
            use_neox_rope: false,
            ssm_pool: Mutex::new(crate::backends::ssm_pool::SsmStatePool::new()),
            vulkan: None,
            cuda_device_id: 0,
        }
    }

    /// Select the CUDA GPU ordinal this backend will bind to (used by multi-GPU TP ranks).
    pub fn set_cuda_device_id(&mut self, device_id: usize) {
        self.cuda_device_id = device_id;
    }

    /// Construct a backend bound to a `llm_kernel::VulkanContext` for portable
    /// Vulkan/WGSL GPU compute (`VulkanBackend` delegates here).
    pub fn new_vulkan(vk: std::sync::Arc<llm_kernel::VulkanContext>) -> Self {
        let mut s = Self::new();
        s.vulkan = Some(vk);
        s
    }

    /// Model-agnostic and hardware-agnostic causal mask caching to eliminate
    /// per-layer host vector allocations and PCIe host-to-device transfers.
    /// `window`, when `Some(w)`, additionally excludes keys older than `w`
    /// tokens relative to each query (`seq_len_before + q_idx - k_idx >= w`)
    /// - needed whenever a sliding-window layer's un-narrowed, full K/V
    /// history is passed in directly (a single prefill chunk longer than
    /// the window itself: see the `PagedAttention` match arm's comment on
    /// why narrowing to one global window is wrong in that case).
    fn get_causal_mask(
        &self,
        num_tokens: usize,
        total_seq_len: usize,
        seq_len_before: usize,
        window: Option<usize>,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let key = (num_tokens, total_seq_len, window, dtype);
        {
            let cache = self.causal_mask_cache.lock();
            if let Some(mask) = cache.get(&key) {
                if mask.device().same_device(device) {
                    return Ok(mask.clone());
                }
            }
        }

        let mut mask_vec = vec![0.0f32; num_tokens * total_seq_len];
        for q_idx in 0..num_tokens {
            for k_idx in 0..total_seq_len {
                let too_future = k_idx > seq_len_before + q_idx;
                let too_old = match window {
                    Some(w) => (seq_len_before + q_idx).saturating_sub(k_idx) >= w,
                    None => false,
                };
                if too_future || too_old {
                    mask_vec[q_idx * total_seq_len + k_idx] = f32::NEG_INFINITY;
                }
            }
        }
        let mask = Tensor::from_vec(mask_vec, (1, num_tokens, total_seq_len), device)?.to_dtype(dtype)?;
        self.causal_mask_cache.lock().insert(key, mask.clone());
        Ok(mask)
    }

    /// Whether `name`'s weights live on the accelerator (no host copy when
    /// used). Names this backend does not hold count as resident.
    fn weight_on_device(&self, name: &str) -> bool {
        if let Some(qm) = self.qmatmul_cache.lock().get(name) {
            return !crate::backends::moe::qmatmul_device(qm).is_cpu();
        }
        if let Some(qt) = self.quantized_weights.get(name) {
            return !qt.device().is_cpu();
        }
        if let Some(v) = self.moe_split_experts.get(name) {
            return v.first().is_some_and(|qm| !crate::backends::moe::qmatmul_device(qm).is_cpu());
        }
        if let Some(t) = self.deq_cache.lock().get(name) {
            return !t.device().is_cpu();
        }
        self.weights.get(name).map_or(true, |t| !t.device().is_cpu())
    }

    /// Per-op verdict for CUDA-graph capture from weight residency: a MatMul
    /// with a host-resident weight copies through the host, and a MoE layer is
    /// capturable only on its fused device path (stacked device experts, device
    /// router and shared expert); host-grouped MoE layers sync on segment sizes.
    fn op_capture_residency(&self, g: &ComputeGraph) -> Vec<bool> {
        g.ops
            .iter()
            .map(|op| match op {
                Operator::MatMul { weight, .. } => self.weight_on_device(weight),
                Operator::MoE { router_weight, packed_experts, shared_expert, .. } => {
                    let Some(p) = packed_experts else { return false };
                    let stacked = [&p.gate_exps, &p.up_exps, &p.down_exps].iter().all(|n| {
                        self.quantized_weights
                            .get(n.as_str())
                            .is_some_and(crate::backends::moe::qtensor_supports_fused_cuda_moe)
                    });
                    let shared_ok = shared_expert.as_ref().map_or(true, |sh| {
                        [&sh.gate_proj, &sh.up_proj, &sh.down_proj].iter().all(|n| self.weight_on_device(n))
                    });
                    let gate_ok = p.shared_expert_gate.as_ref().map_or(true, |n| self.weight_on_device(n));
                    stacked && shared_ok && gate_ok && self.weight_on_device(router_weight)
                }
                _ => true,
            })
            .collect()
    }

    /// Decide, per MoE layer, how its stacked experts execute: a layer whose
    /// three `[E, out, in]` tensors all sit on CUDA in a fused-kernel format
    /// keeps them stacked; any other layer (host-resident after placement,
    /// Metal, other formats) is split once into per-expert matrices so the
    /// forward pass never re-slices or re-copies expert bytes.
    fn prepare_moe_experts(&mut self) -> Result<()> {
        self.moe_split_experts.clear();
        let Some(g) = self.graph.as_ref() else { return Ok(()) };
        let triples: Vec<[String; 3]> = g
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::MoE { packed_experts: Some(p), .. } => {
                    Some([p.gate_exps.clone(), p.up_exps.clone(), p.down_exps.clone()])
                }
                _ => None,
            })
            .collect();
        let (mut stacked, mut split_dev, mut split_host) = (0usize, 0usize, 0usize);
        for names in triples {
            let fused = names.iter().all(|n| {
                self.quantized_weights
                    .get(n)
                    .is_some_and(crate::backends::moe::qtensor_supports_fused_cuda_moe)
            });
            if fused {
                stacked += 1;
                continue;
            }
            let mut any = false;
            for n in names {
                if let Some(qt) = self.quantized_weights.remove(&n) {
                    let parts = crate::backends::moe::split_stacked_experts(&qt)
                        .with_context(|| format!("splitting MoE experts {n}"))?;
                    any = true;
                    if qt.device().is_cpu() { split_host += 1 } else { split_dev += 1 }
                    self.moe_split_experts.insert(n, parts);
                }
            }
            if !any {
                // Dense (unquantized) stacked experts: executed via get_weight.
                continue;
            }
        }
        if stacked + split_dev + split_host > 0 {
            println!(
                "  [moe] {stacked} layer(s) stacked on device (fused decode + grouped prefill), \
                 {split_dev} expert tensor(s) split on device, {split_host} split in host RAM"
            );
        }
        Ok(())
    }

    fn get_inv_freq(&self, head_dim: usize, rope_theta: f32, device: &Device) -> Result<Tensor> {
        // `rope_theta == 0.0` is this codebase's "no RoPE on this layer"
        // convention (see `apply_rope`/`apply_rope_q`'s own early return) -
        // `1/0^x` would produce `inf`, so skip building/caching anything
        // real for it; the caller discards this value immediately anyway.
        if rope_theta == 0.0 {
            return Tensor::zeros((1, head_dim / 2), DType::F32, device).map_err(Into::into);
        }
        let key = (head_dim, rope_theta.to_bits());
        if let Some(cached) = self.inv_freq_cache.lock().get(&key) {
            return Ok(cached.clone());
        }
        let half_dim = head_dim / 2;
        let mut inv_freq = crate::backends::attention::build_inv_freq(half_dim, head_dim, rope_theta, device)?;
        // Apply standard GGUF per-dimension RoPE frequency divisors (`rope_freqs.weight`,
        // used by Gemma-4 proportional RoPE, Llama-3/YaRN, LongRoPE, etc.) whenever the
        // tensor length matches this layer's `half_dim`.
        let mut tmp_cache = HashMap::new();
        if let Ok(rf) = self.get_weight("rope_freqs.weight", &mut tmp_cache) {
            if rf.elem_count() == half_dim {
                let rf_f32 = rf.to_device(device)?.to_dtype(DType::F32)?.reshape((1, half_dim))?;
                inv_freq = inv_freq.broadcast_div(&rf_f32)?;
            }
        }
        self.inv_freq_cache.lock().insert(key, inv_freq.clone());
        Ok(inv_freq)
    }

    /// Cached lookup for the Hadamard rotation matrix applied before Q8/Q4
    /// KV quantization - see `hadamard_cache`'s doc comment for why this is
    /// safe to cache (pure function of `head_dim`, an architecture
    /// constant, cast to a fixed compute dtype).
    fn get_hadamard(&self, head_dim: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        let key = (head_dim, dtype);
        if let Some(cached) = self.hadamard_cache.lock().get(&key) {
            return Ok(cached.clone());
        }
        let r_vec = generate_hadamard_orthogonal(head_dim);
        let r_tensor = Tensor::from_vec(r_vec, (head_dim, head_dim), device)?.to_dtype(dtype)?;
        self.hadamard_cache.lock().insert(key, r_tensor.clone());
        Ok(r_tensor)
    }

    /// After the GGUF caches are filled: unquantized matmul weights (F16/BF16/
    /// F32 GGUF tensors, which candle wraps as an F32 `QMatMul::Tensor`) become
    /// dense, pre-transposed weights in `matmul_dtype`; tied embedding tables
    /// that double as the LM head are stored in `matmul_dtype` too. Truly
    /// quantized tensors keep their quantized kernels.
    fn densify_unquantized_matmuls(&mut self) -> Result<()> {
        if self.device.is_cpu() || self.matmul_dtype == DType::F32 {
            return Ok(());
        }
        let mm_dt = self.matmul_dtype;
        let (matmul_names, embed_names): (std::collections::HashSet<String>, std::collections::HashSet<String>) =
            match self.graph.as_ref() {
                Some(g) => (
                    g.ops.iter().filter_map(|op| match op { Operator::MatMul { weight, .. } => Some(weight.clone()), _ => None }).collect(),
                    g.ops.iter().filter_map(|op| match op { Operator::Embed { weight, .. } => Some(weight.clone()), _ => None }).collect(),
                ),
                None => return Ok(()),
            };
        let mut moved = 0usize;
        {
            let mut qcache = self.qmatmul_cache.lock();
            let mut dq = self.deq_cache.lock();
            let names: Vec<String> = qcache.keys().cloned().collect();
            for name in names {
                let dense = match qcache.get(&name) {
                    Some(candle_core::quantized::QMatMul::Tensor(t)) | Some(candle_core::quantized::QMatMul::TensorF16(t)) => t.clone(),
                    _ => continue,
                };
                // Only weights consumed by `MatMul` ops (other ops, e.g. the
                // PLE projection, expect the original layout).
                if dense.rank() != 2 || embed_names.contains(&name) || !matmul_names.contains(&name) {
                    continue;
                }
                // Native F16 GGUF weights stay on the exact F32 path: BF16
                // would drop mantissa bits, and an overflow-guarded F16 GEMM
                // costs more launches than it saves. BF16 / genuine F32 data
                // become dense BF16.
                let native = native_half_dtype(&dense, mm_dt)?;
                if native == DType::F16 {
                    continue;
                }
                let prepared = dense.t()?.contiguous()?.to_dtype(native)?;
                qcache.remove(&name);
                dq.insert(name.clone(), prepared);
                self.pretransposed_matmul_weights.insert(name);
                moved += 1;
            }
            for name in matmul_names.intersection(&embed_names) {
                if let Some(w) = dq.get(name) {
                    if w.dtype() == DType::F32 {
                        let c = w.to_dtype(native_half_dtype(w, mm_dt)?)?;
                        dq.insert(name.clone(), c);
                    }
                }
            }
        }
        if moved > 0 {
            println!("  [matmul] {moved} unquantized GGUF matmul weights -> dense {mm_dt:?}");
        }
        Ok(())
    }

    /// Set an explicit custom mmproj path for vision/audio encoders.
    pub fn set_mmproj_path(&mut self, path: std::path::PathBuf) {
        self.custom_mmproj_path = Some(path);
    }

    /// Thin wrapper: resolve a weight tensor by delegating to `WeightStore`.
    ///
    /// This keeps the ~20 call sites in `forward_pass` unchanged while the
    /// actual resolution logic lives in `weights.rs`.
    /// The vision encoder on the compute device, loading it on first use.
    fn vision_encoder_on_device(&self) -> Result<std::sync::Arc<VisionEncoder>> {
        let mut slot = self.vision_encoder.lock();
        if let Some(enc) = slot.as_ref() {
            return Ok(enc.clone());
        }
        let src = self.vision_src.as_ref().ok_or_else(|| anyhow!("this model has no usable vision encoder"))?;
        println!("  [mmproj] loading vision encoder onto the device (first image request)");
        let enc = std::sync::Arc::new(
            VisionEncoder::load(src, &self.device).context("loading the vision encoder onto the device")?,
        );
        *slot = Some(enc.clone());
        Ok(enc)
    }

    /// The audio encoder on the compute device, loading it on first use.
    fn audio_encoder_on_device(&self) -> Result<std::sync::Arc<AudioEncoder>> {
        let mut slot = self.audio_encoder.lock();
        if let Some(enc) = slot.as_ref() {
            return Ok(enc.clone());
        }
        let src = self.audio_src.as_ref().ok_or_else(|| anyhow!("this model has no usable audio encoder"))?;
        println!("  [mmproj] loading audio encoder onto the device (first audio request)");
        let enc = std::sync::Arc::new(
            AudioEncoder::load(src, &self.device).context("loading the audio encoder onto the device")?,
        );
        *slot = Some(enc.clone());
        Ok(enc)
    }

    fn get_weight(&self, name: &str, local_cache: &mut HashMap<String, Tensor>) -> Result<Tensor> {
        let store = WeightStore {
            weights: &self.weights,
            deq_cache: &self.deq_cache,
            quantized_weights: &self.quantized_weights,
            gpu_cache_bytes: &self.gpu_cache_bytes,
            gpu_cache_budget: self.gpu_cache_budget,
            explicit_dequantize: self.explicit_dequantize,
            device: &self.device,
        };
        store.get(name, local_cache)
    }
}

/// State-pool key offset for SSM primitives mapped from ATen IR, so their
/// pools never share keys with builder ops keyed by layer index.
const SSM_PRIMITIVE_STATE_BASE: usize = 1 << 20;

impl LlmBackend for CandleBackend {
    fn load_weights(&mut self, path: &Path) -> Result<ModelMeta> {
        self.load_model(path)
    }

    fn forward_pass(&self, batch: &BatchInput) -> Result<BatchOutput> {
        self.run_step(batch)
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
        let free = match crate::profile::device_free_bytes(&self.device) {
            Some(f) => f as usize,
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
        crate::backends::cuda_graph::trim_graph_memory(&self.device);
    }

    fn clear_sequence(&self, seq_id: SeqId) {
        let blocks_to_clear = {
            let mut seq_blocks_map = self.seq_blocks.lock();
            seq_blocks_map.remove(&seq_id)
        };
        if let Some(blocks) = blocks_to_clear {
            let mut cache = self.gpu_kv_cache.lock();
            let n_layers = self.kv_config.n_layers;
            for layer_idx in 0..n_layers {
                for &block_id in &blocks {
                    cache.remove(&(layer_idx, block_id));
                }
            }
        }
        // Must be cleared alongside gpu_kv_cache: if `seq_id` gets reused for
        // a different sequence later, a stale entry here would make the next
        // forward_pass call wrongly believe it can append onto someone else's
        // history instead of rebuilding from scratch.
        self.kv_history_cache.lock().retain(|(sid, _), _| *sid != seq_id);
        self.ssm_pool.lock().clear_sequence(seq_id);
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
        sample_logits(logits, params, token_history)
    }

    fn kv_cache_config(&self) -> KvCacheConfig {
        self.kv_config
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
