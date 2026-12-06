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





#[derive(Clone)]
pub(crate) struct BlockData {
    pub k: Tensor,
    pub k_scale: Option<Tensor>,
    pub v: Tensor,
    pub v_scale: Option<Tensor>,
}

fn generate_hadamard_orthogonal(d: usize) -> Vec<f32> {
    let mut p2 = 1;
    while p2 * 2 <= d {
        p2 *= 2;
    }
    
    let mut h = vec![0.0f32; d * d];
    let mut h_sub = vec![1.0f32; p2 * p2];
    let mut step = 1;
    while step < p2 {
        for i in 0..step {
            for j in 0..step {
                let val = h_sub[i * p2 + j];
                h_sub[i * p2 + (j + step)] = val;
                h_sub[(i + step) * p2 + j] = val;
                h_sub[(i + step) * p2 + (j + step)] = -val;
            }
        }
        step *= 2;
    }
    
    let scale = 1.0 / (p2 as f32).sqrt();
    for i in 0..p2 {
        for j in 0..p2 {
            h[i * d + j] = h_sub[i * p2 + j] * scale;
        }
    }
    for i in p2..d {
        h[i * d + i] = 1.0;
    }
    h
}

fn quantize(x: &Tensor, dtype: KvDtype, comp_dtype: DType) -> Result<(Tensor, Tensor)> {
    let dev = x.device();
    let abs_x = x.abs()?;
    let max_val = abs_x.max_keepdim(3)?;
    
    let max_quant = match dtype {
        KvDtype::Q8 => 127.0f32,
        KvDtype::Q4 => 7.0f32,
        _ => 1.0f32,
    };
    
    let scale = max_val.affine(1.0 / max_quant as f64, 0.0)?.broadcast_add(&Tensor::new(1e-5f32, dev)?.to_dtype(comp_dtype)?)?;
    let scaled = x.broadcast_div(&scale)?;
    let rounded = scaled.round()?;
    
    let offset = match dtype {
        KvDtype::Q8 => 128.0f32,
        KvDtype::Q4 => 8.0f32,
        _ => 0.0f32,
    };
    
    let u8_tensor = rounded.affine(1.0, offset as f64)?.to_dtype(DType::U8)?;
    Ok((u8_tensor, scale))
}

fn dequantize(u8_tensor: &Tensor, scale: &Tensor, dtype: KvDtype, comp_dtype: DType) -> Result<Tensor> {
    let f_tensor = u8_tensor.to_dtype(comp_dtype)?;
    let offset = match dtype {
        KvDtype::Q8 => 128.0f32,
        KvDtype::Q4 => 8.0f32,
        _ => 0.0f32,
    };
    let centered = f_tensor.affine(1.0, -offset as f64)?;
    let dequantized = centered.broadcast_mul(scale)?;
    Ok(dequantized)
}

/// Best-effort EOS token id resolution from a GGUF file's `tokenizer.ggml.tokens`
/// vocabulary array, tried only when the explicit `tokenizer.ggml.eos_token_id`
/// metadata key is absent. GGUF's tokens array is index-addressed by token id,
/// so a candidate string's array position IS its token id.
/// Finds EVERY candidate string present in this vocabulary, not just the
/// first match - a real checkpoint's chat-template turn-end token is often
/// a SEPARATE valid stop id from its primary EOS (see `eos_token_ids`'s own
/// doc comment on why checking only one is a real, confirmed bug).
fn find_eos_in_gguf_tokens(
    metadata: &std::collections::HashMap<String, candle_core::quantized::gguf_file::Value>,
    candidates: &[&str],
) -> Vec<u32> {
    let mut found = Vec::new();
    if let Some(candle_core::quantized::gguf_file::Value::Array(arr)) = metadata.get("tokenizer.ggml.tokens") {
        for cand in candidates {
            if let Some(idx) = arr.iter().position(
                |v| matches!(v, candle_core::quantized::gguf_file::Value::String(s) if s == cand)
            ) {
                found.push(idx as u32);
            }
        }
    }
    found
}

/// Best-effort EOS token id resolution from a HF model directory's
/// `tokenizer_config.json` (`added_tokens_decoder`) or `tokenizer.json`
/// (`added_tokens`), tried only when `config.json`'s `eos_token_id` is absent.
/// Finds EVERY candidate string present across these files, not just the
/// first match - see `find_eos_in_gguf_tokens`'s doc comment for why.
fn find_eos_in_hf_tokenizer_files(model_dir: &Path, candidates: &[&str]) -> Vec<u32> {
    let mut found = Vec::new();
    for fname in ["tokenizer_config.json", "tokenizer.json"] {
        let Ok(contents) = std::fs::read_to_string(model_dir.join(fname)) else { continue };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&contents) else { continue };

        if let Some(decoder) = v.get("added_tokens_decoder").and_then(|d| d.as_object()) {
            for (id_str, tok) in decoder {
                if let Some(content) = tok.get("content").and_then(|c| c.as_str()) {
                    if candidates.contains(&content) {
                        if let Ok(id) = id_str.parse::<u32>() {
                            found.push(id);
                        }
                    }
                }
            }
        }
        if let Some(arr) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for tok in arr {
                if let Some(content) = tok.get("content").and_then(|c| c.as_str()) {
                    if candidates.contains(&content) {
                        if let Some(id) = tok.get("id").and_then(|i| i.as_u64()) {
                            found.push(id as u32);
                        }
                    }
                }
            }
        }
    }
    found
}

/// Model-agnostic mmproj (multimodal projector) file discovery for a GGUF base
/// model path: strips the base model's extension/quantization-tag suffix and
/// tries a handful of common mmproj filename patterns, falling back to a
/// same-directory scan for any `*mmproj*.gguf` file. Returns `None` if nothing
/// is found (callers decide their own fallback — e.g. some fall back to the
/// base model path itself, on the assumption the vision/audio tower may be
/// embedded in the same GGUF file; others just skip the encoder).
///
/// Previously this ~50-line block was duplicated 3 times (once each for
/// mmproj-metadata merging, VisionEncoder loading, and AudioEncoder loading) —
/// factored into this single helper so the discovery logic can't drift.
fn find_mmproj_path(base_path: &Path) -> Option<std::path::PathBuf> {
    let base = base_path.to_string_lossy();
    // Strip any quantisation suffix (e.g. .Q4_K_M, .Q8_0, .BF16, .F16) and the
    // .gguf extension to get the base model name stem.
    let stem = if let Some(pos) = base.rfind('.') {
        let without_ext = &base[..pos]; // remove .gguf
        if let Some(q_pos) = without_ext.rfind('.') {
            without_ext[..q_pos].to_string()
        } else {
            without_ext.to_string()
        }
    } else {
        base.to_string()
    };
    let suffixes = [
        "-mmproj-f16.gguf",
        ".mmproj.gguf",
        "-mmproj.gguf",
        ".BF16-mmproj.gguf",
        "-mmproj-f32.gguf",
    ];
    for suffix in &suffixes {
        let candidate = format!("{}{}", stem, suffix);
        if std::path::Path::new(&candidate).exists() {
            return Some(std::path::PathBuf::from(candidate));
        }
    }
    // Fall back to a same-directory scan for any file matching `*<stem_prefix>*mmproj*.gguf`.
    let model_file_stem = base_path.file_stem()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let model_prefix = model_file_stem.split('-').next().unwrap_or(&model_file_stem);

    if let Some(parent) = base_path.parent() {
        if let Ok(entries) = std::fs::read_dir(parent) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() {
                    let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
                    if name.contains("mmproj") && name.ends_with(".gguf") && (name.contains(model_prefix) || model_file_stem.contains(name.split('-').next().unwrap_or(""))) {
                        return Some(p);
                    }
                }
            }
        }
        // HF GGUF repos commonly ship a bare `mmproj-<dtype>.gguf` next to the
        // model (one projector per folder). Prefer the highest-precision
        // half/full format, deterministically.
        if let Ok(entries) = std::fs::read_dir(parent) {
            let rank = |n: &str| -> u8 {
                if n.contains("f16") && !n.contains("bf16") { 0 } else if n.contains("bf16") { 1 } else if n.contains("f32") { 2 } else { 3 }
            };
            let mut cands: Vec<(u8, String, std::path::PathBuf)> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .filter_map(|p| {
                    let n = p.file_name()?.to_string_lossy().to_lowercase();
                    (n.starts_with("mmproj") && n.ends_with(".gguf")).then(|| (rank(&n), n, p))
                })
                .collect();
            cands.sort();
            if let Some((_, _, p)) = cands.into_iter().next() {
                return Some(p);
            }
        }
    }
    None
}

fn update_block_tensor(
    block_tensor: &Tensor,
    slice_tensor: &Tensor,
    start_offset: usize,
    chunk_len: usize,
) -> Result<Tensor> {
    let block_size = block_tensor.dim(1)?;
    let end_offset = start_offset + chunk_len;
    
    let left = if start_offset > 0 {
        Some(block_tensor.narrow(1, 0, start_offset)?)
    } else {
        None
    };
    
    let right = if end_offset < block_size {
        Some(block_tensor.narrow(1, end_offset, block_size - end_offset)?)
    } else {
        None
    };
    
    let res = match (left, right) {
        (Some(l), Some(r)) => {
            Tensor::cat(&[&l, slice_tensor, &r], 1)?
        }
        (Some(l), None) => {
            Tensor::cat(&[&l, slice_tensor], 1)?
        }
        (None, Some(r)) => {
            Tensor::cat(&[slice_tensor, &r], 1)?
        }
        (None, None) => {
            slice_tensor.clone()
        }
    };
    Ok(res)
}

/// Full block-gather-and-reconstruct fallback: dequantizes and concatenates
/// every stored block for this sequence/layer, from scratch. This is what
/// every decode step did unconditionally before the `kv_history_cache` fast
/// path was added below - O(total context length) of tensor work per layer,
/// per single new token, which is the dominant real cost of long-context
/// decode (confirmed by direct benchmarking: decode throughput dropped from
/// ~31 t/s at a 28-token context to ~16 t/s at a 278-token context on the
/// same 3B model/hardware, far more than a model this size should degrade
/// over such a small range). Kept as the correctness-guaranteed fallback for
/// cache misses (new sequence, evicted/reused seq_id, quantized KV dtype).
#[allow(clippy::too_many_arguments)]
fn rebuild_kv_history_from_blocks(
    gpu_cache: &HashMap<(usize, BlockId), BlockData>,
    src_layer: usize,
    block_table: &[BlockId],
    offset: usize,
    this_seq_len: usize,
    block_size: usize,
    dtype: KvDtype,
    compute_dtype: DType,
    n_rep: usize,
) -> Result<(Tensor, Tensor)> {
    let total_len = offset + this_seq_len;
    let num_active_blocks = std::cmp::min(
        (total_len + block_size - 1) / block_size,
        block_table.len(),
    );
    let mut k_blocks = Vec::with_capacity(num_active_blocks);
    let mut v_blocks = Vec::with_capacity(num_active_blocks);

    for &block_id in &block_table[0..num_active_blocks] {
        let block_data = gpu_cache.get(&(src_layer, block_id))
            .ok_or_else(|| anyhow!("Block ID {} not found for layer {}", block_id, src_layer))?;

        let k_deq = if dtype == KvDtype::Q8 || dtype == KvDtype::Q4 {
            dequantize(&block_data.k, block_data.k_scale.as_ref().unwrap(), dtype, compute_dtype)?
        } else {
            block_data.k.clone()
        };
        let v_deq = if dtype == KvDtype::Q8 || dtype == KvDtype::Q4 {
            dequantize(&block_data.v, block_data.v_scale.as_ref().unwrap(), dtype, compute_dtype)?
        } else {
            block_data.v.clone()
        };

        k_blocks.push(k_deq.squeeze(0)?);
        v_blocks.push(v_deq.squeeze(0)?);
    }

    let k_hist_squeezed = Tensor::cat(&k_blocks, 0)?.narrow(0, 0, total_len)?;
    let v_hist_squeezed = Tensor::cat(&v_blocks, 0)?.narrow(0, 0, total_len)?;

    let k_hist_rep = repeat_kv(k_hist_squeezed.transpose(0, 1)?, n_rep)?.contiguous()?;
    let v_hist_rep = repeat_kv(v_hist_squeezed.transpose(0, 1)?, n_rep)?.contiguous()?;

    Ok((k_hist_rep, v_hist_rep))
}

/// KV bytes per cached token across `kv_layers` at `elem_bytes` per value,
/// plus `extra` bytes per (layer, kv head) (int8 scales).
fn kv_bytes_per_token(meta: &ModelMeta, kv_layers: &[usize], elem_bytes: usize, extra: usize) -> usize {
    kv_layers
        .iter()
        .map(|&l| 2 * meta.n_kv_heads * (meta.get_head_dim(l) * elem_bytes + extra))
        .sum()
}

/// `LLM_KV_DTYPE=auto` policy: int8 pages when the F16 cache for the target
/// token budget (`LLM_KV_TARGET_TOKENS`, default 32768 = the default serving
/// block pool) does not fit in free device memory after weights minus the
/// activation reserve (`LLM_VRAM_RESERVE_MB`, default 1024). Decided once at
/// load from measured free memory - no per-model rules.
fn auto_kv_wants_q8(device: &Device, meta: &ModelMeta, kv_layers: &[usize]) -> bool {
    if kv_layers.is_empty() {
        return false;
    }
    let Some(free) = crate::profile::device_free_bytes(device) else {
        return false;
    };
    let reserve = std::env::var("LLM_VRAM_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mb| mb << 20)
        .unwrap_or(1 << 30);
    let target = std::env::var("LLM_KV_TARGET_TOKENS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(32768);
    let f16 = kv_bytes_per_token(meta, kv_layers, 2, 0) as u64 * target;
    let q8 = kv_bytes_per_token(meta, kv_layers, 1, 4) as u64 * target;
    let avail = free.saturating_sub(reserve);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if f16 > avail {
        println!(
            "  [kv] auto: F16 KV for {target} tokens needs {:.2} GiB, {:.2} GiB available -> int8 KV ({:.2} GiB)",
            gib(f16),
            gib(avail),
            gib(q8)
        );
        true
    } else {
        false
    }
}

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
    kv_history_cache: Mutex<HashMap<(SeqId, usize), (usize, Tensor, Tensor)>>,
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

    /// Execute any declarative `GraphIr` (e.g. exported from HF/PyTorch for
    /// TimesFM, Diffusion DiT/UNet, encoders, or novel architectures) directly
    /// tensor-in -> tensor-out using this backend's device and weight caches.
    ///
    /// On CUDA, fixed-shape runs are automatically captured and replayed via `IrGraphCache`.
    pub fn execute_ir_graph(
        &self,
        ir: &crate::graph::GraphIr,
        inputs: HashMap<String, Tensor>,
    ) -> Result<HashMap<String, Tensor>> {
        ir.validate()?;
        let outs = self
            .ir_graphs
            .lock()
            .run_or_capture(&self.device, inputs, |in_map| {
                self.execute_ir_graph_eager(ir, in_map)
            })?;
        let mut out_map = HashMap::with_capacity(ir.outputs.len());
        for (name, t) in ir.outputs.iter().zip(outs.into_iter()) {
            out_map.insert(name.clone(), t);
        }
        Ok(out_map)
    }

    fn execute_ir_graph_eager(
        &self,
        ir: &crate::graph::GraphIr,
        inputs: HashMap<String, Tensor>,
    ) -> Result<Vec<Tensor>> {
        let mut activations = inputs;
        let mut local_cache: HashMap<String, Tensor> = HashMap::new();

        for op in &ir.graph.ops {
            if let Operator::Aten { target, args, kwargs, outputs } = op {
                let dev = self.device.clone();
                let seq_len = activations
                    .get("input_ids")
                    .and_then(|t| t.dims().last().copied())
                    .unwrap_or(1);
                crate::backends::aten::execute(
                    target, args, kwargs, outputs, &mut activations, &dev, seq_len,
                    |w| Ok(self.get_weight(w, &mut local_cache)?.to_device(&dev)?),
                )?;
                continue;
            }
            if crate::backends::ir_ops::try_execute_ir_op(
                op,
                &mut activations,
                |w| self.get_weight(w, &mut local_cache),
            )? {
                continue;
            }
            match op {
                Operator::MatMul { input, weight, bias, output } => {
                    let x = activations.get(input)
                        .ok_or_else(|| anyhow!("IR MatMul: missing input '{input}'"))?.clone();
                    let qm_opt = if self.explicit_dequantize {
                        None
                    } else {
                        self.qmatmul_cache.lock().get(weight).cloned()
                    };
                    let mut y = if let Some(qm) = qm_opt {
                        let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x };
                        crate::backends::moe::qmatmul_forward_any(&qm, &x_f32)?
                    } else {
                        let w = self.get_weight(weight, &mut local_cache)?.to_device(x.device())?;
                        let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x };
                        let w_f32 = if w.dtype() != DType::F32 { w.to_dtype(DType::F32)? } else { w };
                        let w_t = if self.pretransposed_matmul_weights.contains(weight) { w_f32 } else { w_f32.t()? };
                        let dims = x_f32.dims().to_vec();
                        let k = *dims.last().ok_or_else(|| anyhow!("IR MatMul: scalar input"))?;
                        let m: usize = dims[..dims.len() - 1].iter().product();
                        let out_2d = x_f32.contiguous()?.reshape((m, k))?.matmul(&w_t)?;
                        let n = out_2d.dim(1)?;
                        let mut out_dims = dims;
                        *out_dims.last_mut().unwrap() = n;
                        out_2d.reshape(out_dims.as_slice())?
                    };
                    if let Some(b_name) = bias {
                        let b = self.get_weight(b_name, &mut local_cache)?.to_device(y.device())?.to_dtype(y.dtype())?;
                        y = y.broadcast_add(&b)?;
                    }
                    activations.insert(output.clone(), y);
                }
                Operator::RMSNorm { input, weight, output, eps } => {
                    let x = activations.get(input)
                        .ok_or_else(|| anyhow!("IR RMSNorm: missing input '{input}'"))?.clone();
                    let w = self.get_weight(weight, &mut local_cache)?.to_device(x.device())?;
                    let y = RmsNorm::new(w, *eps as f64, false).forward(&x)?;
                    activations.insert(output.clone(), y);
                }
                Operator::Activation { input, output, act } => {
                    let x = activations.get(input)
                        .ok_or_else(|| anyhow!("IR Activation: missing input '{input}'"))?.clone();
                    let y = match act {
                        HiddenAct::SiLU => candle_nn::ops::silu(&x)?,
                        HiddenAct::GeLU => x.gelu()?,
                        HiddenAct::ReLU2 => x.relu()?.sqr()?,
                    };
                    activations.insert(output.clone(), y);
                }
                Operator::Add { lhs, rhs, output } => {
                    let l = activations.get(lhs).ok_or_else(|| anyhow!("IR Add: missing '{lhs}'"))?.clone();
                    let r = activations.get(rhs).ok_or_else(|| anyhow!("IR Add: missing '{rhs}'"))?.clone();
                    let r = if r.dtype() != l.dtype() { r.to_dtype(l.dtype())? } else { r };
                    activations.insert(output.clone(), l.broadcast_add(&r)?);
                }
                Operator::Mul { lhs, rhs, output } => {
                    let l = activations.get(lhs).ok_or_else(|| anyhow!("IR Mul: missing '{lhs}'"))?.clone();
                    let r = activations.get(rhs).ok_or_else(|| anyhow!("IR Mul: missing '{rhs}'"))?.clone();
                    let r = if r.dtype() != l.dtype() { r.to_dtype(l.dtype())? } else { r };
                    activations.insert(output.clone(), l.broadcast_mul(&r)?);
                }
                Operator::Scale { input, scale, output } => {
                    let x = activations.get(input).ok_or_else(|| anyhow!("IR Scale: missing '{input}'"))?.clone();
                    activations.insert(output.clone(), (x * (*scale as f64))?);
                }
                other => {
                    return Err(anyhow!(
                        "Operator {:?} requires autoregressive forward_pass (KV cache); not supported in stateless execute_ir_graph",
                        other
                    ));
                }
            }
        }

        let mut out_vec = Vec::with_capacity(ir.outputs.len());
        for name in &ir.outputs {
            let t = activations.remove(name)
                .ok_or_else(|| anyhow!("IR graph did not produce declared output '{name}'"))?;
            out_vec.push(t);
        }
        Ok(out_vec)
    }

    /// Load raw `.safetensors` weights from `model_dir` onto the best available
    /// hardware device (CUDA / Metal / CPU via `HardwareProfile`) for stateless
    /// `execute_ir_graph` execution (TimesFM, Diffusion, Encoders, etc.).
    pub fn load_safetensors_weights_for_ir(&mut self, model_dir: &Path) -> Result<Device> {
        let mut sf_files = Vec::new();
        let mut total_bytes = 0u64;
        for entry in std::fs::read_dir(model_dir)?.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                total_bytes += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                sf_files.push(p);
            }
        }
        if sf_files.is_empty() {
            return Err(anyhow!("No .safetensors files found in {}", model_dir.display()));
        }
        sf_files.sort();
        let profile = crate::profile::HardwareProfile::get();
        let target = profile.choose_device(total_bytes)
            .map_err(|e| anyhow!("Refusing to load IR weights: {e}"))?;
        let dev = match target {
            crate::profile::BackendChoice::Cuda => {
                let d = Device::new_cuda_with_stream(0)?;
                #[cfg(feature = "cuda")]
                if let Device::Cuda(ref cd) = d {
                    // SAFETY: single-stream serialized execution; event tracking blocks CUDA graph capture.
                    unsafe { cd.cuda_stream().context().disable_event_tracking(); }
                }
                d
            }
            crate::profile::BackendChoice::Metal => Device::new_metal(0)?,
            crate::profile::BackendChoice::Vulkan | crate::profile::BackendChoice::Cpu => Device::Cpu,
        };
        self.device = dev.clone();
        self.compute_dtype = DType::F32;
        self.weights.clear();
        for sf in sf_files {
            let loaded = crate::loader::safetensors::load_filtered(&sf, &dev, |_| true)?;
            self.weights.extend(loaded);
        }
        Ok(dev)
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

    /// Cached lookup for RoPE's `inv_freq` table - see `inv_freq_cache`'s
    /// doc comment for why this is safe to cache (pure function of
    /// `(head_dim, rope_theta)`, both model-architecture constants).
    /// Ensure every non-shared layer's paged KV pool has capacity for at least
    /// `need_blocks` pages. Called BEFORE CUDA graph capture/replay so no pool
    /// reallocation can happen inside a captured graph. Returns the current pool
    /// generation counter.
    /// Vulkan: upload every MatMul weight once into a persistent device
    /// buffer - GGUF blocks verbatim where a WGSL decoder exists, F16
    /// otherwise (dense checkpoints, other quant formats). Weights that
    /// cannot be uploaded (shape, device limits) are listed and stay on the
    /// CPU path.
    fn upload_vulkan_weights(&mut self) -> Result<()> {
        let Some(vk) = self.vulkan.clone() else { return Ok(()) };
        let Some(g) = self.graph.as_ref() else { return Ok(()) };
        let names: std::collections::BTreeSet<String> = g
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::MatMul { weight, .. } => Some(weight.clone()),
                _ => None,
            })
            .collect();
        let upload_f16 = |name: &str, t: &Tensor| -> Result<()> {
            let (n, k) = t.dims2()?;
            let halves: Vec<half::f16> = t.to_device(&Device::Cpu)?.to_dtype(DType::F16)?.flatten_all()?.to_vec1()?;
            let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect();
            vk.upload_weight(name, llm_kernel::VkWeightFormat::F16, &bytes, n, k)
        };
        let (mut native, mut as_f16) = (0usize, 0usize);
        let mut failed: Vec<String> = Vec::new();
        let t0 = std::time::Instant::now();
        for name in &names {
            let qm = self.qmatmul_cache.lock().get(name).cloned();
            let res: Result<bool> = match qm {
                Some(QMatMul::QTensor(qt)) => {
                    let (n, k) = qt.shape().dims2()?;
                    match llm_kernel::VkWeightFormat::from_ggml(qt.dtype()).filter(|f| k % f.block().0 == 0) {
                        Some(fmt) => vk.upload_weight(name, fmt, &qt.data()?, n, k).map(|_| true),
                        None => upload_f16(name, &qt.dequantize(&Device::Cpu)?).map(|_| false),
                    }
                }
                Some(QMatMul::Tensor(t)) | Some(QMatMul::TensorF16(t)) => upload_f16(name, &t).map(|_| false),
                None => {
                    let mut lc = HashMap::new();
                    match self.get_weight(name, &mut lc) {
                        Ok(w) => {
                            let w = if self.pretransposed_matmul_weights.contains(name) { w.t()? } else { w };
                            upload_f16(name, &w).map(|_| false)
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            match res {
                Ok(true) => native += 1,
                Ok(false) => as_f16 += 1,
                Err(e) => failed.push(format!("{name} ({e})")),
            }
        }
        for fmt in vk.resident_formats() {
            vk.warm_pipelines(fmt);
        }
        // First dispatch on a fresh buffer pays the driver's residency cost
        // (measured ~14x a warm GEMV); take it here, not in the first prefill.
        for name in &names {
            if let Some((_, k)) = vk.weight_shape(name) {
                vk.matmul_weight(name, &vec![0f32; k], 1)?;
            }
        }
        println!(
            "  [vulkan] {} matmul weights resident on '{}' ({:.2} GiB, {native} in GGUF block format, {as_f16} as F16) in {:.1}s",
            native + as_f16,
            vk.info.name,
            vk.weight_bytes() as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
        if !failed.is_empty() {
            println!("  [vulkan] {} matmul weight(s) stay on the CPU: {}", failed.len(), failed.join(", "));
        }
        Ok(())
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

    fn ensure_paged_kv_pools(&self, meta: &ModelMeta, need_blocks: usize) -> Result<u64> {
        let mut pools = self.paged_kv_pools.lock();
        let mut grew = false;
        let q8 = self.kv_config.dtype == KvDtype::Q8;
        for &layer_idx in &self.kv_layers {
            let cur = pools.get(&layer_idx).map(|p| p.blocks()).transpose()?.unwrap_or(0);
            if cur < need_blocks {
                if !grew && cur > 0 {
                    // Queued work (a launched CUDA graph) may still read the
                    // pools about to be replaced: wait for it before freeing.
                    self.device.synchronize()?;
                }
                let cap = need_blocks.next_power_of_two().max(256);
                let head_dim = meta.get_head_dim(layer_idx);
                let pool = flash_paged::PagedPool::zeros(cap, meta.n_kv_heads, head_dim, self.compute_dtype, q8, &self.device)?;
                if let Some(old) = pools.get(&layer_idx) {
                    pool.copy_from(old)?;
                }
                pools.insert(layer_idx, pool);
                grew = true;
            }
        }
        drop(pools);
        if grew {
            let gen = self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            self.decode_graphs.lock().clear();
            Ok(gen)
        } else {
            Ok(self.paged_kv_pool_gen.load(std::sync::atomic::Ordering::SeqCst))
        }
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

/// quant-performance-plan.md Phase 1.1: coarse per-operator-type bucket used
/// by `forward_pass`'s `LLM_PROFILE_STEP` instrumentation. Buckets by what
/// kind of work an operator represents (matmul-heavy, attention, norm, ...)
/// rather than by exact `Operator` variant name, since several variants
/// (Rope/RopeQ/RopeSkip, Softcap/Scale/TensorScale) are cheap and only
/// meaningful in aggregate.
/// One line per load: where the dense weights ended up. Host-resident
/// weights read every token are the usual reason for slow decode, so the
/// largest ones are named.
fn log_weight_placement(weights: &HashMap<String, Tensor>, device: &Device) {
    if device.is_cpu() || weights.is_empty() {
        return;
    }
    let (mut gpu, mut host) = (0u64, 0u64);
    let mut host_list: Vec<(u64, &str)> = Vec::new();
    for (name, t) in weights {
        let b = (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        if t.device().is_cpu() {
            host += b;
            host_list.push((b, name.as_str()));
        } else {
            gpu += b;
        }
    }
    host_list.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let top: Vec<String> = host_list.iter().take(3).map(|(b, n)| format!("{n} {:.2} GiB", gib(*b))).collect();
    println!(
        "  [weights] {:.2} GiB on device, {:.2} GiB in host RAM{}",
        gib(gpu),
        gib(host),
        if top.is_empty() { String::new() } else { format!(" (largest host: {})", top.join(", ")) }
    );
}

/// State-pool key offset for SSM primitives mapped from ATen IR, so their
/// pools never share keys with builder ops keyed by layer index.
const SSM_PRIMITIVE_STATE_BASE: usize = 1 << 20;

fn profile_operator_category(op: &Operator) -> &'static str {
    match op {
        Operator::MatMul { .. } | Operator::Conv2d { .. } | Operator::Conv1d { .. } => "matmul",
        Operator::MoE { .. } => "moe",
        Operator::PagedAttention { .. } | Operator::GatedDeltaNet { .. }
        | Operator::CausalConv1d { .. } | Operator::GatedDeltaRule { .. }
        | Operator::Mamba2 { .. } | Operator::ScaledDotProductAttention { .. } => "attention",
        Operator::RMSNorm { .. } | Operator::LayerNorm { .. } | Operator::GroupNorm { .. } | Operator::AddRmsNorm { .. } => "norm",
        Operator::GatedActivation { .. } => "elementwise",
        Operator::Rope { .. } | Operator::RopeQ { .. } | Operator::RopeSkip { .. } => "rope",
        Operator::Aten { .. } => "aten",
        Operator::Activation { .. } | Operator::Mul { .. } | Operator::Add { .. }
        | Operator::Sub { .. } | Operator::Div { .. }
        | Operator::Softcap { .. } | Operator::Scale { .. } | Operator::TensorScale { .. }
        | Operator::ExtractQGate { .. }
        | Operator::Reshape { .. } | Operator::Permute { .. } | Operator::Concat { .. }
        | Operator::Slice { .. } | Operator::Softmax { .. }
        | Operator::Tanh { .. } | Operator::Sigmoid { .. } | Operator::Relu { .. } | Operator::Exp { .. } => "elementwise",
        Operator::Embed { .. } | Operator::PleInput { .. } | Operator::PleLayer { .. } => "embed_ple",
        Operator::VisualEmbed { .. } | Operator::SpliceTensors { .. }
        | Operator::AudioEmbed { .. } | Operator::SpliceAudioTensors { .. }
        | Operator::DeepStackFuse { .. } => "multimodal",
    }
}

impl LlmBackend for CandleBackend {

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

    fn load_weights(&mut self, path: &Path) -> Result<ModelMeta> {
        let is_gguf = path.is_file() && path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.to_lowercase() == "gguf").unwrap_or(false);
        self.weights_from_gguf = is_gguf;

        // Estimate model size in bytes from files on disk
        let mut estimated_bytes = 0;
        if path.is_file() {
            estimated_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        } else if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() {
                        if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                            let ext_lower = ext.to_lowercase();
                            // Weight files only: IR sidecars (`*.ir.*`) and
                            // `mmproj` media projectors are not text weights.
                            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                            let sidecar = fname.contains(".ir.") || fname.starts_with("mmproj");
                            if ext_lower == "safetensors" && !sidecar {
                                // Text tensors only (header read); media towers load lazily.
                                estimated_bytes += crate::loader::safetensors::text_tensor_bytes(&p)
                                    .unwrap_or_else(|_| std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
                            } else if (ext_lower == "bin" || ext_lower == "gguf") && !sidecar {
                                estimated_bytes += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                            }
                        }
                    }
                }
            }
        }

        // Hardware-aware dynamic device selection via HardwareProfile.
        // `choose_device` deliberately returns `Err` when the model won't fit in
        // either VRAM or system RAM ("clean error > OS kill" — see its doc comment);
        // swallowing that with `unwrap_or(Cpu)` would defeat that safety mechanism
        // entirely, so we propagate it instead of guessing.
        let profile = crate::profile::HardwareProfile::get();
        let target_backend = profile.choose_device(estimated_bytes)
            .map_err(|e| anyhow!("Refusing to load model: {e}"))?;

        // Explicit, narrow opt-in escape hatch: if a GPU device fails to initialize
        // (driver/runtime issue, not a capacity issue — HardwareProfile already
        // decided the model fits), the default is a hard `Err` per CLAUDE.md's
        // "no silent fallback to a different backend" rule. Setting
        // LLM_ALLOW_CPU_FALLBACK=1 opts into the old silent-downgrade behavior,
        // loudly logged, for environments that would rather run slow than not run.
        let allow_cpu_fallback = std::env::var("LLM_ALLOW_CPU_FALLBACK").is_ok();
        let dev = match target_backend {
            crate::profile::BackendChoice::Cuda => {
                match Device::new_cuda_with_stream(self.cuda_device_id) {
                    Ok(d) => {
                        #[cfg(feature = "cuda")]
                        if let Device::Cuda(cd) = &d {
                            // SAFETY: CandleBackend executes all GPU ops on this single
                            // dedicated stream (serialized by the engine thread), so
                            // cross-stream event tracking is unnecessary and disabling it
                            // avoids event-capture restrictions for CUDA graphs.
                            unsafe { cd.disable_event_tracking(); }
                        }
                        d
                    }
                    Err(e) if allow_cpu_fallback => {
                        tracing::warn!(
                            "CUDA init failed ({e}); LLM_ALLOW_CPU_FALLBACK=1 set, falling back to CPU (SLOW)"
                        );
                        Device::Cpu
                    }
                    Err(e) => {
                        return Err(anyhow!(
                            "CUDA device init failed ({e}) and HardwareProfile selected CUDA \
                             for this model. Not silently falling back to CPU (set \
                             LLM_ALLOW_CPU_FALLBACK=1 to opt into that instead)."
                        ));
                    }
                }
            }
            crate::profile::BackendChoice::Metal => {
                match Device::new_metal(0) {
                    Ok(d) => d,
                    Err(e) if allow_cpu_fallback => {
                        tracing::warn!(
                            "Metal init failed ({e}); LLM_ALLOW_CPU_FALLBACK=1 set, falling back to CPU (SLOW)"
                        );
                        Device::Cpu
                    }
                    Err(e) => {
                        return Err(anyhow!(
                            "Metal device init failed ({e}) and HardwareProfile selected Metal \
                             for this model. Not silently falling back to CPU (set \
                             LLM_ALLOW_CPU_FALLBACK=1 to opt into that instead)."
                        ));
                    }
                }
            }
            crate::profile::BackendChoice::Vulkan => {
                if self.vulkan.is_none() {
                    let vk = std::sync::Arc::new(llm_kernel::VulkanContext::try_new()?);
                    println!(
                        "  [vulkan] executing compute kernels on '{}' ({})",
                        vk.info.name, vk.info.backend
                    );
                    self.vulkan = Some(vk);
                }
                Device::Cpu
            }
            crate::profile::BackendChoice::Cpu => Device::Cpu,
        };
        self.device = dev.clone();
        // Activation dtype: BF16 wherever the device computes BF16 correctly
        // (F32 exponent range - no F16 overflow - and no per-op casts around
        // BF16 GEMMs); F16 on accelerators without it; F32 on CPU. Norms and
        // softmax still accumulate in F32 internally.
        self.compute_dtype = if dev.is_cpu() {
            DType::F32
        } else if std::env::var("LLM_ACT_DTYPE").as_deref() == Ok("f16") {
            DType::F16
        } else {
            match probe_bf16_matmul(&dev) {
                DType::BF16 => DType::BF16,
                _ => DType::F16,
            }
        };
        // Recurrent (SSM / DeltaNet) state storage: BF16 alongside BF16
        // activations (half the per-sequence state memory - vLLM does the
        // same); F32 otherwise. The recurrences always compute in F32.
        // LLM_SSM_STATE_DTYPE=f32 keeps full-precision storage.
        {
            let ssm_dt = if self.compute_dtype == DType::BF16
                && std::env::var("LLM_SSM_STATE_DTYPE").as_deref() != Ok("f32")
            {
                DType::BF16
            } else {
                DType::F32
            };
            let mut pool = crate::backends::ssm_pool::SsmStatePool::new();
            pool.set_dtype(ssm_dt)?;
            *self.ssm_pool.lock() = pool;
        }

        // Determine cache budget dynamically (leave 2.0 GB headroom for activations/KV cache)
        let vram_headroom_bytes: u64 = 2_000 * 1024 * 1024;
        let mut free_vram = profile.gpu_vram_free_bytes.unwrap_or(0);
        if free_vram == 0 && !dev.is_cpu() {
            // HardwareProfile could not measure free VRAM/unified memory. Rather than
            // guessing a generous 6-8 GB is available (which contradicts this project's
            // own HardwareProfile design of never guessing VRAM — see choose_device's
            // "clean error > OS kill" doc comment), fall back to a small, conservative
            // fixed budget and say so loudly. Worst case this under-utilizes VRAM;
            // it will never overcommit it.
            const CONSERVATIVE_UNMEASURED_VRAM_BYTES: u64 = 1_500 * 1024 * 1024; // 1.5 GB
            tracing::warn!(
                "Free VRAM/Unified Memory could not be measured for {:?}; using a conservative \
                 {:.1} GB budget instead of assuming several GB are free.",
                dev, CONSERVATIVE_UNMEASURED_VRAM_BYTES as f64 / 1e9
            );
            free_vram = CONSERVATIVE_UNMEASURED_VRAM_BYTES;
        }
        self.gpu_cache_budget = free_vram.saturating_sub(vram_headroom_bytes);
        tracing::info!(
            "GPU cache budget: {:.1} GB (free VRAM/Unified Memory: {:.1} GB)",
            self.gpu_cache_budget as f64 / 1e9,
            free_vram as f64 / 1e9
        );

        let mut weights: HashMap<String, Tensor> = HashMap::new();
        // Per-dimension RoPE frequency divisors derived from an HF config
        // (same semantics as GGUF's `rope_freqs.weight`), installed below.
        let mut config_rope_freqs: Option<Tensor> = None;
        let mut quantized_weights: HashMap<String, candle_core::quantized::QTensor> = HashMap::new();
        let mut packed_qmatmuls: HashMap<String, candle_core::quantized::QMatMul> = HashMap::new();

        let mut meta = if is_gguf {
            let mut file = std::fs::File::open(path)
                .context(format!("Failed to open GGUF file: {:?}", path))?;
            let model = candle_core::quantized::gguf_file::Content::read(&mut file).map_err(|e| {
                // candle-core's GGUF header parser aborts the ENTIRE file scan
                // (not just the offending tensor) the moment it hits a GGML
                // tensor dtype id it doesn't recognize - confirmed via a real
                // GGUF file (a Qwen2.5-0.5B "Q2_K" export that mixes in
                // llama.cpp's newer IQ4_NL "importance quantization" format
                // for most weight tensors, dtype id 20). candle-core 0.9.2
                // has no dequantization support for ANY IQ-series type
                // (IQ1_S/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_NL/IQ3_S/IQ2_S/IQ4_XS/
                // IQ1_M - confirmed by grepping its source), so this is a
                // real, currently-unsupported quantization family, not a
                // corrupt file. Give an actionable message instead of the
                // raw parser error, which just says "unknown dtype for
                // tensor N" with no indication of what that means or what
                // to do about it.
                let msg = e.to_string();
                if msg.contains("unknown dtype for tensor") {
                    anyhow!(
                        "GGUF file {:?} uses a quantization format this build doesn't support \
                         yet ({msg}). This usually means an \"IQ\"-series type (IQ4_NL, IQ2_XXS, \
                         etc. - llama.cpp's newer \"importance quantization\" formats), which the \
                         underlying candle-core tensor library has no dequantization support for \
                         at all. Classic quant types (F16/F32/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, \
                         and the K-quant family Q2_K..Q8_K) all work fine - try a different quant \
                         of the same model (Q4_K_M and Q8_0 are usually safe choices; `llm pull` \
                         warns about this before downloading when it can detect it from the \
                         filename).",
                        path
                    )
                } else {
                    anyhow::Error::new(e).context("Failed to read GGUF content")
                }
            })?;

            // Discover and load mmproj metadata if a matching mmproj file exists.
            // An explicit --mmproj-path always wins over auto-discovery: several
            // real GGUF publishers (e.g. unsloth) name mmproj files generically
            // (`mmproj-BF16.gguf`, no model-name prefix), which auto-discovery's
            // name-matching heuristic can't find even when the file is right next
            // to the model — confirmed via a real gemma-4-E2B-it + mmproj-BF16.gguf
            // pair silently running text-only despite --mmproj-path being passed.
            let mut mmproj_metadata = HashMap::new();
            let mmproj_path = self.custom_mmproj_path.clone().or_else(|| find_mmproj_path(path));
            if let Some(ref mp_path) = mmproj_path {
                tracing::info!("Discovered mmproj file at {:?}; loading its metadata...", mp_path);
                if let Ok(mut mp_file) = std::fs::File::open(mp_path) {
                    if let Ok(mp_model) = candle_core::quantized::gguf_file::Content::read(&mut mp_file) {
                        mmproj_metadata = mp_model.metadata;
                    }
                }
            }

            // `general.architecture` and `tokenizer.ggml.tokens` are mandatory GGUF
            // fields for any real model file. Guessing "llama"/a fixed vocab size
            // when they're absent would silently misclassify the architecture (and
            // thus mis-route arch-specific behavior like Gemma's tied-embedding /
            // activation heuristics below) or size the lm_head against the wrong
            // vocabulary — a corrupt/non-model GGUF file must fail loudly here
            // instead of quietly loading with wrong assumptions.
            let arch = match model.metadata.get("general.architecture") {
                Some(candle_core::quantized::gguf_file::Value::String(s)) => s.as_str(),
                _ => bail!(
                    "GGUF file {:?} is missing required 'general.architecture' metadata; \
                     cannot determine model architecture",
                    path
                ),
            };

            let vocab_size = match model.metadata.get("tokenizer.ggml.tokens") {
                Some(candle_core::quantized::gguf_file::Value::Array(arr)) => arr.len(),
                _ => bail!(
                    "GGUF file {:?} is missing required 'tokenizer.ggml.tokens' metadata; \
                     cannot determine vocabulary size",
                    path
                ),
            };

            let n_layers = meta_u32_agnostic(&model.metadata, "block_count")
                .ok_or_else(|| anyhow!("Missing block_count in GGUF metadata"))? as usize;

            let hidden_dim = meta_u32_agnostic(&model.metadata, "embedding_length")
                .ok_or_else(|| anyhow!("Missing embedding_length in GGUF metadata"))? as usize;

            let first_nonzero_u32_array = |suffix: &str| -> Option<u32> {
                let key = find_meta_key(&model.metadata, suffix)?;
                match model.metadata.get(&key)? {
                    candle_core::quantized::gguf_file::Value::Array(arr) => arr.iter().find_map(|v| {
                        let n = match v {
                            candle_core::quantized::gguf_file::Value::U32(x) => *x,
                            candle_core::quantized::gguf_file::Value::I32(x) if *x > 0 => *x as u32,
                            candle_core::quantized::gguf_file::Value::U64(x) => *x as u32,
                            _ => 0,
                        };
                        if n > 0 { Some(n) } else { None }
                    }),
                    _ => None,
                }
            };

            let intermediate_dim = meta_u32_agnostic(&model.metadata, "feed_forward_length")
                .or_else(|| first_nonzero_u32_array("feed_forward_length"))
                .ok_or_else(|| anyhow!("Missing feed_forward_length in GGUF metadata"))? as usize;

            let n_heads = meta_u32_agnostic(&model.metadata, "attention.head_count")
                .ok_or_else(|| anyhow!("Missing head_count in GGUF metadata"))? as usize;

            let n_kv_heads = meta_u32_agnostic(&model.metadata, "attention.head_count_kv")
                .or_else(|| first_nonzero_u32_array("attention.head_count_kv"))
                .unwrap_or(n_heads as u32) as usize;

            let max_seq_len = meta_u32_agnostic(&model.metadata, "context_length")
                .unwrap_or(4096) as usize;

            let rope_theta = meta_f32_agnostic(&model.metadata, "rope.freq_base")
                .unwrap_or(10000.0);

            let head_dim = if let Some(info) = model.tensor_infos.get("blk.0.attn_q.weight") {
                info.shape.dims()[0] / n_heads
            } else if let Some(info) = model.tensor_infos.get("blk.0.attn_q") {
                info.shape.dims()[0] / n_heads
            } else {
                meta_u32_agnostic(&model.metadata, "attention.key_length")
                    .unwrap_or((hidden_dim / n_heads) as u32) as usize
            };

            let rms_norm_eps = meta_f32_agnostic(&model.metadata, "attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6);

            // Do not silently assume Llama's EOS id (2) when metadata lacks an
            // explicit one. A real checkpoint's chat-template turn-end token
            // (e.g. `<end_of_turn>`) can be a SEPARATE valid stop id from its
            // primary metadata EOS, not just a fallback for when that's
            // absent - checking vocab candidates only when the primary is
            // missing silently missed a real stop condition whenever both
            // exist (the same class of bug `eos_token_ids` was introduced to
            // fix for the HF/safetensors path - this closes it for GGUF too).
            let mut eos_token_ids: Vec<u32> = meta_u32(&model.metadata, "tokenizer.ggml.eos_token_id")
                .into_iter().collect();
            eos_token_ids.extend(find_eos_in_gguf_tokens(
                &model.metadata,
                &["<end_of_turn>", "<turn|>", "<|im_end|>", "<|endoftext|>", "</s>"],
            ));
            // Order-preserving dedup (NOT sort+dedup): `eos_token_id()`'s
            // single-value getter takes `.first()`, which must stay the real
            // primary metadata EOS id, not whichever value happens to sort
            // smallest.
            let mut seen = std::collections::HashSet::new();
            eos_token_ids.retain(|id| seen.insert(*id));
            if eos_token_ids.is_empty() {
                tracing::warn!(
                    "Could not determine an EOS token id for {:?} from GGUF metadata or \
                     common tokenizer vocab entries; generation will not stop on EOS \
                     (only max_new_tokens bounds it) unless the caller resolves \
                     additional EOS candidates itself.",
                    path
                );
            }
            self.eos_token_ids = eos_token_ids;

            tracing::info!("Loading {} GGUF tensors as QTensor", model.tensor_infos.len());

            // Single source of truth for Gemma-family detection, shared with model/config.rs
            // (see `is_gemma_arch`'s doc comment). GGUF only exposes a single
            // `general.architecture` string, so `architectures` is empty here.
            let is_gemma = crate::types::is_gemma_arch(arch, &[]);

            // Detect tied embeddings from GGUF tensor presence rather than arch name.
            // If neither "output.weight" nor "lm_head.weight" exists as a tensor, the model
            // uses tied embeddings (shares token_embd.weight for both input and output projection).
            // Computed up-front (tensor_infos is fully populated before any tensor is read) so the
            // VRAM-preload fast path below can use this generic, metadata-driven flag directly
            // instead of re-deriving a Gemma-only arch-name check.
            let has_dedicated_lm_head = model.tensor_infos.contains_key("output.weight")
                || model.tensor_infos.contains_key("lm_head.weight")
                || model.tensor_infos.contains_key("output_norm.weight") && model.tensor_infos.contains_key("output.weight");
            // For Gemma, always tie (embed_scale requires the shared weight).
            let tie_word_embeddings = is_gemma || !has_dedicated_lm_head;

            // Budgeted device placement (partial offload). Tensors are ranked
            // generically and placed on the accelerator in order while they
            // fit `gpu_cache_budget` (free memory minus the KV/activation
            // headroom); the rest stay in host RAM and run there:
            //   0. small non-matmul tensors (norms, biases; dequantized F32)
            //   1. dense 2D matmuls, layer order (attention, dense/shared FFN,
            //      router, output head) - touched by every token
            //   2. stacked [E, out, in] expert tensors, layer order - each token
            //      reads only K of E experts, so they are the cheapest to host
            //   3. token-embedding tables (F32; a host lookup costs one row copy)
            // Previously matmuls were put on the device until an allocation
            // failed, leaving no memory for the embedding/KV/activations.
            let tensor_class = |name: &str| -> (bool, bool, bool) {
                let l = name.to_lowercase();
                let is_per_layer_embd = l.contains("per_layer_token_embd");
                let host_only = l.contains("freq") || l.contains("rot") || is_per_layer_embd;
                let is_non_matmul = l.contains("embed") || l.contains("embd") || l.contains("norm")
                    || l.contains("bias") || l.contains("scale") || l.contains("freq")
                    || l.contains("rotors") || l.contains("rot") || l.contains("ssm_conv1d")
                    || l.ends_with("ssm_a") || l.ends_with("ssm_d");
                (is_non_matmul, host_only, is_per_layer_embd)
            };
            const TIED_HEAD_KEY: &str = "\0tied_lm_head";
            let mut on_device: std::collections::HashSet<String> = std::collections::HashSet::new();
            if !self.device.is_cpu() && !self.explicit_dequantize {
                let quant_bytes = |info: &candle_core::quantized::gguf_file::TensorInfo| -> u64 {
                    let n = info.shape.elem_count() as u64;
                    let bs = info.ggml_dtype.block_size() as u64;
                    n.div_ceil(bs) * info.ggml_dtype.type_size() as u64
                };
                let layer_of = |name: &str| -> usize {
                    name.strip_prefix("blk.")
                        .and_then(|r| r.split('.').next())
                        .and_then(|n| n.parse().ok())
                        .unwrap_or(usize::MAX)
                };
                let mut ranked: Vec<(u8, usize, String, u64)> = Vec::new();
                for (name, info) in model.tensor_infos.iter() {
                    let (is_non_matmul, host_only, _) = tensor_class(name);
                    if host_only {
                        continue;
                    }
                    let l = name.to_lowercase();
                    let f32_bytes = info.shape.elem_count() as u64 * 4;
                    let rank = if is_non_matmul {
                        if l.contains("embed") || l.contains("embd") { (3, f32_bytes) } else { (0, f32_bytes) }
                    } else if info.shape.rank() == 3 {
                        (2, quant_bytes(info))
                    } else {
                        (1, quant_bytes(info))
                    };
                    ranked.push((rank.0, layer_of(name), name.clone(), rank.1));
                    if name == "token_embd.weight" && tie_word_embeddings {
                        ranked.push((1, usize::MAX, TIED_HEAD_KEY.to_string(), quant_bytes(info)));
                    }
                }
                ranked.sort();
                let (mut used, mut host_bytes, mut host_experts) = (0u64, 0u64, 0usize);
                for (prio, _, name, bytes) in &ranked {
                    if used + bytes <= self.gpu_cache_budget {
                        used += bytes;
                        on_device.insert(name.clone());
                    } else {
                        host_bytes += bytes;
                        if *prio == 2 {
                            host_experts += 1;
                        }
                    }
                }
                if host_bytes > 0 {
                    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                    println!(
                        "  [weights] GGUF partial offload: {:.2} GiB on device, {:.2} GiB in host RAM \
                         ({host_experts} stacked expert tensor(s) on host; budget {:.2} GiB)",
                        gib(used),
                        gib(host_bytes),
                        gib(self.gpu_cache_budget)
                    );
                }
            }
            for name in model.tensor_infos.keys() {
                let is_token_embd = name == "token_embd.weight";
                let (is_non_matmul, _, _) = tensor_class(name);
                let load_device = if self.explicit_dequantize {
                    Device::Cpu
                } else if on_device.contains(name) || (is_non_matmul && self.use_vram_embeddings) {
                    self.device.clone()
                } else {
                    Device::Cpu
                };
                let qt = match model.tensor(&mut file, name, &load_device) {
                    Ok(qt) => qt,
                    Err(e) if !load_device.is_cpu() => {
                        tracing::warn!("Failed to load tensor {} on {:?} ({e}); falling back to CPU", name, load_device);
                        model.tensor(&mut file, name, &Device::Cpu)
                            .with_context(|| format!("Failed to read tensor {}", name))?
                    }
                    Err(e) => return Err(anyhow::Error::new(e).context(format!("Failed to read tensor {}", name))),
                };
                let hf_name = map_gguf_name(name);
                quantized_weights.insert(hf_name, qt);

                // For tied-embedding architectures (Gemma), also load the token embedding on CUDA
                // so the lm_head MatMul can use it as a QMatMul without CPU→GPU copy every decode step.
                if is_token_embd && tie_word_embeddings && !self.explicit_dequantize
                    && (self.device.is_cpu() || on_device.contains(TIED_HEAD_KEY))
                {
                    if let Ok(qt_cuda) = model.tensor(&mut file, name, &self.device) {
                        quantized_weights.insert("lm_head.weight".to_string(), qt_cuda);
                    }
                }
            }

            let has_vision_ir = self.custom_mmproj_path.as_ref().is_some_and(|p| {
                p.to_string_lossy().ends_with(".ir.json") && p.is_file()
            }) || path.parent().is_some_and(|d| d.join("vision.ir.json").is_file());
            let has_vision_encoder = has_vision_ir || match model.metadata.get("clip.has_vision_encoder")
                .or_else(|| mmproj_metadata.get("clip.has_vision_encoder")) {
                Some(candle_core::quantized::gguf_file::Value::Bool(b)) => *b,
                _ => false,
            };
            let has_audio_encoder = match model.metadata.get("clip.has_audio_encoder")
                .or_else(|| mmproj_metadata.get("clip.has_audio_encoder")) {
                Some(candle_core::quantized::gguf_file::Value::Bool(b)) => *b,
                _ => false,
            };
            let audio_hidden_dim = meta_u32(&model.metadata, "clip.audio.embedding_length")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.embedding_length"))
                .map(|v| v as usize);
            let audio_block_count = meta_u32(&model.metadata, "clip.audio.block_count")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.block_count"))
                .map(|v| v as usize);
            let audio_embedding_length = meta_u32(&model.metadata, "clip.audio.embedding_length")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.embedding_length"))
                .map(|v| v as usize);
            let audio_num_mel_bins = meta_u32(&model.metadata, "clip.audio.num_mel_bins")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.num_mel_bins"))
                .map(|v| v as usize);
            let vision_hidden_dim = meta_u32(&model.metadata, "clip.vision.embedding_length")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.embedding_length"))
                .map(|v| v as usize);
            let vision_patch_size = meta_u32(&model.metadata, "clip.vision.patch_size")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.patch_size"))
                .map(|v| v as usize);
            let vision_image_size = meta_u32(&model.metadata, "clip.vision.image_size")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.image_size"))
                .map(|v| v as usize);
            let vision_num_layers = meta_u32(&model.metadata, "clip.vision.block_count")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.block_count"))
                .map(|v| v as usize);
            let vision_num_heads = meta_u32(&model.metadata, "clip.vision.attention.head_count")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.attention.head_count"))
                .map(|v| v as usize);
            let vision_projection_dim = meta_u32(&model.metadata, "clip.vision.projection_dim")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.projection_dim"))
                .map(|v| v as usize);
            let spatial_merge_size = meta_u32(&model.metadata, "clip.vision.spatial_merge_size")
                .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.spatial_merge_size"))
                .map(|v| v as usize);

            let is_deepstack_layers = match model.metadata.get("clip.vision.is_deepstack_layers")
                .or_else(|| mmproj_metadata.get("clip.vision.is_deepstack_layers")) {
                Some(candle_core::quantized::gguf_file::Value::Array(arr)) => {
                    Some(arr.iter().map(|v| match v {
                        candle_core::quantized::gguf_file::Value::Bool(b) => *b,
                        _ => false,
                    }).collect())
                }
                _ => None,
            };

            let projector_type = match model.metadata.get("clip.vision.projector_type")
                .or_else(|| mmproj_metadata.get("clip.vision.projector_type"))
                .or_else(|| model.metadata.get("clip.projector_type"))
                .or_else(|| mmproj_metadata.get("clip.projector_type")) {
                Some(candle_core::quantized::gguf_file::Value::String(s)) => Some(s.clone()),
                _ => None,
            };

            let shared_kv_layers = meta_u32_agnostic(&model.metadata, "attention.shared_kv_layers")
                .map(|v| v as usize);

            let sliding_window_pattern = match find_meta_key(&model.metadata, "attention.sliding_window_pattern") {
                Some(key) => match model.metadata.get(&key) {
                    Some(candle_core::quantized::gguf_file::Value::Array(arr)) => {
                        Some(arr.iter().map(|v| match v {
                            candle_core::quantized::gguf_file::Value::Bool(b) => *b,
                            _ => false,
                        }).collect::<Vec<bool>>())
                    }
                    _ => None,
                },
                None => None,
            };

            let sliding_window = meta_u32_agnostic(&model.metadata, "attention.sliding_window")
                .map(|v| v as usize);

            let key_length = meta_u32_agnostic(&model.metadata, "attention.key_length")
                .map(|v| v as usize);

            let key_length_swa = meta_u32_agnostic(&model.metadata, "attention.key_length_swa")
                .map(|v| v as usize);
            self.rope_dim = meta_u32_agnostic(&model.metadata, "rope.dimension_count")
                .map(|v| v as usize);
            // llama.cpp GGUF convention: only Llama/Mistral/Granite/DeepSeek2 permute
            // Q/K weights to interleaved (NORM) RoPE; Gemma, Qwen2/3, Phi, StarCoder2,
            // StableLM, OLMo2, GPT-NeoX, Falcon, Command-R, Nemotron keep half-split
            // (NEOX) RoPE in GGUF.
            self.use_neox_rope = matches!(
                arch,
                "gemma" | "gemma2" | "gemma3" | "gemma3n" | "gemma4" | "gemma4n"
                | "qwen2" | "qwen2moe" | "qwen2vl" | "qwen3" | "qwen3moe" | "qwen35"
                | "phi" | "phi2" | "phi3" | "phi4"
                | "olmo" | "olmo2" | "olmo3" | "olmoe"
                | "starcoder2" | "stablelm" | "gptneox" | "falcon"
                | "command-r" | "nemotron" | "nemotron_h"
            );

            let rope_theta_swa = meta_f32_agnostic(&model.metadata, "rope.freq_base_swa");

            let final_logit_softcapping = meta_f32_agnostic(&model.metadata, "final_logit_softcapping");

            let ple_dim = meta_u32_agnostic(&model.metadata, "embedding_length_per_layer_input")
                .map(|v| v as usize);

            // Detect activation function from GGUF metadata first, then fall back to arch heuristic.
            // GGUF key: "<arch>.feed_forward_type" (e.g. "llama.feed_forward_type" = "SiLU")
            let feed_forward_type = find_meta_key(&model.metadata, "feed_forward_type")
                .and_then(|k| model.metadata.get(&k))
                .and_then(|v| if let candle_core::quantized::gguf_file::Value::String(s) = v { Some(s.to_lowercase()) } else { None });
            let hidden_act = match feed_forward_type.as_deref() {
                Some(s) if s.contains("relu2") || s.contains("relu_sq") => HiddenAct::ReLU2,
                Some(s) if s.contains("gelu") => HiddenAct::GeLU,
                Some(s) if s.contains("silu") || s.contains("swiglu") => HiddenAct::SiLU,
                _ => if arch == "nemotron_h" { HiddenAct::ReLU2 } else if is_gemma { HiddenAct::GeLU } else { HiddenAct::SiLU },
            };

            let embed_scale = meta_f32_agnostic(&model.metadata, "embedding_scale")
                .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6)
                .or_else(|| if is_gemma { Some((hidden_dim as f32).sqrt()) } else { None });
            let residual_scale = meta_f32_agnostic(&model.metadata, "residual_scale")
                .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6);
            let attention_scale = meta_f32_agnostic(&model.metadata, "attention.scale")
                .filter(|&v| v > 0.0);
            // GGUF `{arch}.logit_scale` is a divisor (`logits = logits / logit_scale`, e.g. Granite 8.0).
            let logit_scale = meta_f32_agnostic(&model.metadata, "logit_scale")
                .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6)
                .map(|v| 1.0 / v);
            let num_experts_per_tok = meta_u32_agnostic(&model.metadata, "expert_used_count")
                .map(|v| v as usize);
            // Qwen1.5-MoE / Qwen2-MoE GGUF uses raw softmax top-k weights (unnormalized)
            // alongside its sigmoid-gated shared expert; Mixtral/others renormalize top-k.
            let norm_topk_prob = arch != "qwen2moe";

            // Model-agnostic chat template - loaded directly from GGUF metadata,
            // falling back to sibling HF sidecar files (`tokenizer_config.json`,
            // `chat_template.jinja`) when the GGUF omits `tokenizer.chat_template`.
            let mut chat_template = match model.metadata.get("tokenizer.chat_template") {
                Some(candle_core::quantized::gguf_file::Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
                _ => None,
            };
            if chat_template.is_none() {
                if let Some(model_dir) = path.parent() {
                    if let Ok(tc_str) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) {
                        if let Ok(tc_val) = serde_json::from_str::<serde_json::Value>(&tc_str) {
                            if let Some(tmpl) = tc_val.get("chat_template").and_then(|v| v.as_str()) {
                                if !tmpl.trim().is_empty() {
                                    chat_template = Some(tmpl.to_string());
                                }
                            }
                        }
                    }
                    if chat_template.is_none() {
                        if let Ok(tmpl) = std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
                            if !tmpl.trim().is_empty() {
                                chat_template = Some(tmpl);
                            }
                        }
                    }
                }
            }

            // Real, generic BOS-prepending signal, read directly from this
            // checkpoint's own GGUF metadata - not an `is_gemma` special
            // case (see `ModelMeta::add_bos_token`'s doc comment). Confirmed
            // real: Gemma-4's own GGUF declares both of these explicitly
            // (`tokenizer.ggml.add_bos_token=true`,
            // `tokenizer.ggml.bos_token_id=2`) - this reads that real
            // declaration directly instead of hardcoding the specific value
            // it happens to resolve to for this one architecture family.
            let add_bos_token = matches!(
                model.metadata.get("tokenizer.ggml.add_bos_token"),
                Some(candle_core::quantized::gguf_file::Value::Bool(true))
            );
            let bos_token_id = meta_u32(&model.metadata, "tokenizer.ggml.bos_token_id");

            // EOS token string for chat formatting (e.g. "<|im_end|>" or "<end_of_turn>")
            let eos_token_str = if is_gemma {
                Some("<end_of_turn>".to_string())
            } else {
                // Try to infer from chat_template
                chat_template.as_deref().and_then(|t| {
                    if t.contains("<|im_end|>") {
                        Some("<|im_end|>".to_string())
                    } else if t.contains("</s>") {
                        Some("</s>".to_string())
                    } else {
                        None
                    }
                })
            };

            ModelMeta {
                vocab_size,
                hidden_dim,
                n_layers,
                n_heads,
                n_kv_heads,
                head_dim,
                intermediate_dim,
                max_seq_len,
                rope_theta,
                weight_dtype: WeightDtype::F32,
                rms_norm_eps,
                tie_word_embeddings,
                hidden_act,
                no_rope_layers: vec![false; n_layers],
                has_vision_encoder,
                vision_hidden_dim,
                vision_patch_size,
                vision_image_size,
                vision_num_layers,
                vision_num_heads,
                vision_projection_dim,
                spatial_merge_size,
                is_deepstack_layers,
                projector_type,
                has_audio_encoder,
                audio_hidden_dim,
                audio_block_count,
                audio_embedding_length,
                audio_num_mel_bins,
                image_token_count: None,
                audio_token_count: None,
                shared_kv_layers,
                sliding_window_pattern,
                sliding_window,
                key_length,
                key_length_swa,
                rope_theta_swa,
                final_logit_softcapping,
                is_gemma,
                ple_dim,
                embed_scale,
                residual_scale,
                attention_scale,
                logit_scale,
                num_experts_per_tok,
                norm_topk_prob,
                arch: arch.to_string(),
                chat_template,
                eos_token_str,
                add_bos_token,
                bos_token_id,
            }
        } else {
            let model_dir = if path.is_file() {
                path.parent().unwrap_or(Path::new("."))
            } else {
                path
            };
            let config_path = model_dir.join("config.json");
            let mut meta = parse_config(&config_path)
                .context("Failed to parse config.json in CandleBackend")?;

            // `eos_token_id` in a real HF checkpoint is commonly a LIST, not a
            // single value (Gemma/Llama-3/Qwen often declare both a
            // pretraining EOS and a chat-template turn-end id this way) -
            // reading only a scalar silently drops the others. It also more
            // often lives in `generation_config.json` (the file HF's own
            // `generate()` actually reads this from) than in `config.json`,
            // which may omit it or carry a stale/different value - prefer
            // `generation_config.json` when present, falling back to
            // `config.json`, in that order, merging whichever of them
            // actually declares a value (not both unconditionally).
            // Checks `text_config.eos_token_id` too: real multimodal HF
            // configs (Gemma-4, Qwen-VL, ...) commonly nest the text
            // decoder's own fields there (same convention `parse_config`'s
            // own `lookup` already handles for every OTHER field) - a
            // top-level-only check silently missed it for any such config.
            fn extract_eos_ids(v: &serde_json::Value) -> Vec<u32> {
                fn from_field(v: &serde_json::Value) -> Vec<u32> {
                    match v.get("eos_token_id") {
                        Some(serde_json::Value::Array(arr)) => {
                            arr.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()
                        }
                        Some(id) => id.as_u64().map(|x| x as u32).into_iter().collect(),
                        None => Vec::new(),
                    }
                }
                let top = from_field(v);
                if !top.is_empty() {
                    return top;
                }
                v.get("text_config").map(from_field).unwrap_or_default()
            }
            let eos_token_ids: Vec<u32> = {
                let mut ids = Vec::new();
                let gen_config_path = model_dir.join("generation_config.json");
                if let Ok(contents) = std::fs::read_to_string(&gen_config_path) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&contents) {
                        ids = extract_eos_ids(&v);
                    }
                }
                if ids.is_empty() {
                    let mut file = std::fs::File::open(&config_path)?;
                    let mut contents = String::new();
                    use std::io::Read;
                    file.read_to_string(&mut contents)?;
                    let v: serde_json::Value = serde_json::from_str(&contents)?;
                    ids = extract_eos_ids(&v);
                }
                // Additive, not just a fallback for when the above is empty:
                // a real checkpoint's chat-template turn-end token can be a
                // SEPARATE valid stop id from its primary config-declared
                // EOS (same reasoning as the GGUF path's identical fix just
                // above - see that comment).
                ids.extend(find_eos_in_hf_tokenizer_files(
                    model_dir,
                    &["<|im_end|>", "<end_of_turn>", "<turn|>", "<|endoftext|>", "</s>"],
                ));
                // Order-preserving dedup (NOT sort+dedup): `eos_token_id()`'s
                // single-value getter takes `.first()`, which must stay the
                // real primary EOS id from config, not whichever value
                // happens to sort smallest.
                let mut seen = std::collections::HashSet::new();
                ids.retain(|id| seen.insert(*id));
                ids
            };
            if eos_token_ids.is_empty() {
                tracing::warn!(
                    "Could not determine an EOS token id for {:?} from generation_config.json, \
                     config.json, or tokenizer files; generation will not stop on EOS (only \
                     max_new_tokens bounds it) unless the caller resolves additional \
                     EOS candidates itself.",
                    path
                );
            }
            self.eos_token_ids = eos_token_ids;

            let mut sf_files = Vec::new();
            if path.is_file() {
                sf_files.push(path.to_path_buf());
            } else if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
                        // Skip auxiliary Multi-Token Prediction (MTP) draft-head shards
                        // (e.g. Qwen 3.5's `model_mtp.safetensors`) which are not part of
                        // the main decoder graph.
                        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        if fname.contains("_mtp.") || fname.starts_with("mtp.") {
                            continue;
                        }
                        // Graph-IR sidecars (`graph.ir.constants.safetensors`,
                        // `vision.ir.safetensors`, ...) are loaded by the IR
                        // loader / media encoders, not as checkpoint weights.
                        if fname.contains(".ir.") {
                            continue;
                        }
                        sf_files.push(p);
                    }
                }
            }
            if sf_files.is_empty() {
                return Err(anyhow!("No safetensors files found in {:?}", path));
            }

            // Detect AWQ/GPTQ pre-quantization from config.json (bitsandbytes
            // is rejected earlier in `parse_config`; awq/gptq are allowed
            // through to be dequantized here). Read directly rather than
            // threading a new field through `ModelMeta` (which has ~9
            // construction sites across the codebase) to keep this change's
            // blast radius small.
            let config_value: Option<serde_json::Value> = std::fs::read_to_string(&config_path)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
            let packed_quant: Option<(String, usize)> = config_value.as_ref().and_then(|v| {
                let qc = v.get("quantization_config")?;
                let method = qc.get("quant_method")?.as_str()?.to_lowercase();
                if method == "awq" || method == "gptq" {
                    let group_size = qc.get("group_size").and_then(|g| g.as_u64()).unwrap_or(128) as usize;
                    Some((method, group_size))
                } else {
                    None
                }
            });
            // Detect MLX affine-quantized pre-quantization (see
            // `loader/mlx.rs`'s module doc for the format, verified against
            // a real `mlx-community/*` checkpoint's own bytes) - independent
            // of and mutually exclusive with the AWQ/GPTQ check above (a
            // real checkpoint carries one or the other, never both).
            let mlx_quant: Option<crate::loader::mlx::MlxQuantConfig> = if packed_quant.is_none() {
                match &config_value {
                    // Propagate a real detection error (unsupported mode/bits)
                    // instead of silently treating it as "not MLX-quantized" -
                    // that would fall through to the plain-safetensors path
                    // and load the packed integer bytes as if they were dense
                    // F16/BF16 weights, producing meaningless output with no
                    // warning.
                    Some(v) => crate::loader::mlx::detect_mlx_quantization(v)?,
                    None => None,
                }
            } else {
                None
            };

            // Load all SafeTensors tensors to CPU memory first, at their
            // native dtype (NOT cast to compute_dtype yet: AWQ/GPTQ pack
            // weights as I32, and a raw numeric cast of packed integer bit
            // patterns to F16/F32 would silently produce meaningless values
            // instead of a dequantization - exactly the kind of silent
            // wrong-output failure this project's rules forbid).
            let ct_quant: Option<crate::loader::compressed_tensors::CompressedTensorsFormat> =
                if packed_quant.is_none() && mlx_quant.is_none() {
                    match &config_value {
                        Some(v) => crate::loader::compressed_tensors::detect_compressed_tensors(v)?,
                        None => None,
                    }
                } else {
                    None
                };

            let bnb_quant: Option<crate::loader::bnb::BnbConfig> =
                if packed_quant.is_none() && mlx_quant.is_none() && ct_quant.is_none() {
                    config_value.as_ref().and_then(crate::loader::bnb::detect_bnb_4bit)
                } else {
                    None
                };

            let ms_quant: Option<crate::loader::microscaling::MicroscalingFormat> =
                if packed_quant.is_none() && mlx_quant.is_none() && ct_quant.is_none() && bnb_quant.is_none() {
                    config_value.as_ref().and_then(crate::loader::microscaling::detect_microscaling_quant)
                } else {
                    None
                };

            // Read partial RoPE dimension from HF config.json if declared.
            if let Some(ref cv) = config_value {
                let tc = cv.get("text_config").unwrap_or(cv);
                let full = tc.get("rope_parameters").and_then(|rp| rp.get("full_attention"));
                let proportional = full.and_then(|f| f.get("rope_type")).and_then(|v| v.as_str()) == Some("proportional");
                if proportional {
                    // HF `_compute_proportional_rope_parameters`: over the full
                    // (global) head_dim, the first `factor * hd / 2` frequency
                    // pairs rotate at 1/theta^(2i/hd); the rest get inv_freq 0
                    // (pass through). Expressed as GGUF-style divisors so the
                    // one existing `rope_freqs` path applies it - only to layers
                    // whose half_dim matches (sliding layers keep default RoPE).
                    let hd = tc.get("global_head_dim").or_else(|| tc.get("head_dim"))
                        .and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(meta.head_dim);
                    let factor = full.and_then(|f| f.get("partial_rotary_factor")).and_then(|v| v.as_f64()).unwrap_or(1.0);
                    let angles = ((factor * hd as f64) as usize) / 2;
                    let divisors: Vec<f32> = (0..hd / 2).map(|i| if i < angles { 1.0 } else { 1e30 }).collect();
                    config_rope_freqs = Some(Tensor::from_vec(divisors, hd / 2, &Device::Cpu)?);
                } else {
                    let prf = tc.get("partial_rotary_factor")
                        .or_else(|| tc.get("rope_parameters").and_then(|rp| rp.get("partial_rotary_factor")))
                        .and_then(|v| v.as_f64());
                    if let Some(factor) = prf {
                        if factor > 0.0 && factor < 1.0 {
                            self.rope_dim = Some(((meta.head_dim as f64) * factor).round() as usize);
                        }
                    }
                }
            }

            let mut raw_tensors: HashMap<String, Tensor> = HashMap::new();
            for sf_file in sf_files {
                let loaded = if ct_quant.is_some() || ms_quant.is_some() {
                    crate::loader::compressed_tensors::load_safetensors_supporting_fp8(&sf_file)?
                } else {
                    // Text model only: multimodal towers are loaded by their
                    // own encoders, so never materialize them here.
                    crate::loader::safetensors::load_filtered(&sf_file, &Device::Cpu, |n| {
                        !crate::loader::safetensors::is_media_tower_tensor(n)
                    })?
                };
                for (name, tensor) in loaded {
                    raw_tensors.insert(name, tensor);
                }
            }

            let will_use_aten_ir = model_dir.join("graph.ir.json").exists()
                || matches!(
                    std::env::var("LLM_USE_ATEN_IR").as_deref(),
                    Ok("1") | Ok("true") | Ok("yes")
                );

            if !will_use_aten_ir && raw_tensors.keys().any(|k| k.starts_with("model.language_model.")) {
                let renamed: Vec<(String, String)> = raw_tensors.keys()
                    .filter(|k| k.starts_with("model.language_model."))
                    .map(|k| (k.clone(), format!("model.{}", k.strip_prefix("model.language_model.").unwrap())))
                    .collect();
                for (old_name, new_name) in renamed {
                    if let Some(t) = raw_tensors.remove(&old_name) {
                        raw_tensors.insert(new_name, t);
                    }
                }
            }

            // Some real multimodal-wrapped checkpoints (confirmed against
            // `mlx-community/gemma-4-e2b-it-4bit`'s own safetensors header)
            // nest the ENTIRE text decoder under a `language_model.` prefix
            // (`language_model.model.embed_tokens.weight`,
            // `language_model.model.layers.0...`, `language_model.lm_head.
            // weight`) alongside sibling `vision_tower.*`/`audio_tower.*`
            // trees for the multimodal encoders - a different convention
            // from the flat `model.layers.N...` layout the rest of this
            // loading path (and `scan_tensors`/`build_graph`) expect. Without
            // stripping it, every LLM tensor lookup fails with "Weight
            // 'model.embed_tokens.weight' not found" even though the data is
          // right there under a different name. `vision_tower.`/
            // `audio_tower.` tensors are untouched here - `VisionEncoder`/
            // `AudioEncoder` already load and filter them independently by
            // their own prefix conventions (confirmed working against this
            // same checkpoint).
            if !will_use_aten_ir && raw_tensors.keys().any(|k| k.starts_with("language_model.")) {
                let renamed: Vec<(String, String)> = raw_tensors.keys()
                    .filter(|k| k.starts_with("language_model."))
                    .map(|k| (k.clone(), k.strip_prefix("language_model.").unwrap().to_string()))
                    .collect();
                for (old_name, new_name) in renamed {
                    if let Some(t) = raw_tensors.remove(&old_name) {
                        raw_tensors.insert(new_name, t);
                    }
                }
            }

            let mut cpu_tensors = HashMap::new();
            let mut packed_qmatmul_bytes = 0u64;
            // Reserve 35% of gpu_cache_budget for non-quantized weights (e.g.
            // linear_attn, tied lm_head), multimodal encoders, KV cache, and
            // forward-pass activations so hybrid GPU+CPU offload never OOMs.
            let gpu_budget = (self.gpu_cache_budget * 65) / 100;
            // Helper: pack a single dequantized linear layer straight into compact
            // `QMatMul` (`Q4_0` for 4-bit formats, `Q8_0` for FP8/8-bit), placing it
            // on `self.device` while within `gpu_budget` and spilling cleanly to CPU
            // `QMatMul` once VRAM budget is reached so loading NEVER OOMs.
            let pack_or_dense = |key: String,
                                 deq: Tensor,
                                 ggml_dtype: candle_core::quantized::GgmlDType,
                                 packed_qmatmuls: &mut HashMap<String, candle_core::quantized::QMatMul>,
                                 packed_bytes: &mut u64,
                                 cpu_tensors: &mut HashMap<String, Tensor>,
                                 dev: &Device,
                                 compute_dtype: DType|
             -> Result<()> {
                if !self.explicit_dequantize {
                    let est = match ggml_dtype {
                        candle_core::quantized::GgmlDType::Q4_0 => (deq.elem_count() as u64 * 18) / 32,
                        candle_core::quantized::GgmlDType::Q8_0 => (deq.elem_count() as u64 * 34) / 32,
                        _ => deq.elem_count() as u64,
                    };
                    if dev.is_cpu() || (*packed_bytes + est <= gpu_budget) {
                        if let Some((qm, actual_bytes)) = crate::backends::linear::pack_dense_to_qmatmul(&deq, ggml_dtype, dev)? {
                            if !dev.is_cpu() {
                                *packed_bytes += actual_bytes;
                            }
                            packed_qmatmuls.insert(key, qm);
                            return Ok(());
                        }
                    }
                }
                cpu_tensors.insert(key, deq.to_dtype(compute_dtype)?);
                Ok(())
            };

            if let Some((method, group_size)) = packed_quant {
                let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                for name in raw_tensors.keys() {
                    let comp = if method == "awq" {
                        crate::loader::awq::awq_component(name)
                    } else {
                        crate::loader::gptq::gptq_component(name)
                    };
                    if let Some((base, _)) = comp {
                        bases.insert(base.to_string());
                    }
                }
                for base in &bases {
                    let qweight = raw_tensors.get(&format!("{base}.qweight"))
                        .ok_or_else(|| anyhow!("{method}: missing {base}.qweight"))?;
                    let qzeros = raw_tensors.get(&format!("{base}.qzeros"))
                        .ok_or_else(|| anyhow!("{method}: missing {base}.qzeros"))?;
                    let scales = raw_tensors.get(&format!("{base}.scales"))
                        .ok_or_else(|| anyhow!("{method}: missing {base}.scales"))?;
                    let dequantized = if method == "awq" {
                        crate::loader::awq::dequantize_awq_linear(qweight, qzeros, scales, group_size, &Device::Cpu)?
                    } else {
                        let g_idx = raw_tensors.get(&format!("{base}.g_idx"));
                        crate::loader::gptq::dequantize_gptq_linear(qweight, qzeros, scales, g_idx, group_size, &Device::Cpu)?
                    };
                    pack_or_dense(
                        format!("{base}.weight"),
                        dequantized,
                        candle_core::quantized::GgmlDType::Q4_0,
                        &mut packed_qmatmuls,
                        &mut packed_qmatmul_bytes,
                        &mut cpu_tensors,
                        &self.device,
                        self.compute_dtype,
                    )?;
                }
                for (name, tensor) in raw_tensors {
                    let comp = if method == "awq" {
                        crate::loader::awq::awq_component(&name)
                    } else {
                        crate::loader::gptq::gptq_component(&name)
                    };
                    if comp.is_none() {
                        cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                    }
                }
                tracing::info!(
                    "Loaded {} {method} linear layer(s) into compact Q4_0 QMatMul on {:?}.",
                    bases.len(), self.device
                );
            } else if let Some(mlx_cfg) = mlx_quant {
                let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                for name in raw_tensors.keys() {
                    if let Some((base, "weight")) = crate::loader::mlx::mlx_component(name) {
                        let is_packed = raw_tensors.get(name).map(|t| t.dtype() == DType::U32).unwrap_or(false);
                        let has_scales = raw_tensors.contains_key(&format!("{base}.scales"));
                        let has_biases = raw_tensors.contains_key(&format!("{base}.biases"));
                        if is_packed && has_scales && has_biases {
                            bases.insert(base.to_string());
                        }
                    }
                }
                let target_ggml = if mlx_cfg.bits >= 8 {
                    candle_core::quantized::GgmlDType::Q8_0
                } else {
                    candle_core::quantized::GgmlDType::Q4_0
                };
                for base in &bases {
                    let weight = raw_tensors.get(&format!("{base}.weight"))
                        .ok_or_else(|| anyhow!("mlx: missing {base}.weight"))?;
                    let scales = raw_tensors.get(&format!("{base}.scales"))
                        .ok_or_else(|| anyhow!("mlx: missing {base}.scales"))?;
                    let biases = raw_tensors.get(&format!("{base}.biases"))
                        .ok_or_else(|| anyhow!("mlx: missing {base}.biases"))?;
                    let dequantized = crate::loader::mlx::dequantize_mlx_linear(
                        weight, scales, biases, mlx_cfg.group_size, mlx_cfg.bits, &Device::Cpu,
                    )?;
                    pack_or_dense(
                        format!("{base}.weight"),
                        dequantized,
                        target_ggml,
                        &mut packed_qmatmuls,
                        &mut packed_qmatmul_bytes,
                        &mut cpu_tensors,
                        &self.device,
                        self.compute_dtype,
                    )?;
                }
                for (name, tensor) in raw_tensors {
                    let belongs_to_dequantized_base = crate::loader::mlx::mlx_component(&name)
                        .map(|(base, _kind)| bases.contains(base))
                        .unwrap_or(false);
                    if !belongs_to_dequantized_base {
                        cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                    }
                }
                tracing::info!(
                    "Loaded {} MLX {}-bit linear layer(s) (group_size={}) into compact {:?} QMatMul on {:?}.",
                    bases.len(), mlx_cfg.bits, mlx_cfg.group_size, target_ggml, self.device
                );
            } else if let Some(ct_fmt) = ct_quant {
                use crate::loader::compressed_tensors::{
                    CompressedTensorsFormat, dequantize_fp8_linear, dequantize_pack_quantized_linear,
                };
                match ct_fmt {
                    CompressedTensorsFormat::Fp8 => {
                        let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                        for name in raw_tensors.keys() {
                            if let Some(base) = name.strip_suffix(".weight_scale") {
                                if raw_tensors.contains_key(&format!("{base}.weight")) {
                                    bases.insert(base.to_string());
                                }
                            }
                        }
                        for base in &bases {
                            let w = raw_tensors.get(&format!("{base}.weight"))
                                .ok_or_else(|| anyhow!("compressed-tensors fp8: missing {base}.weight"))?;
                            let s = raw_tensors.get(&format!("{base}.weight_scale"))
                                .ok_or_else(|| anyhow!("compressed-tensors fp8: missing {base}.weight_scale"))?;
                            let deq = dequantize_fp8_linear(w, s, &Device::Cpu)?;
                            pack_or_dense(
                                format!("{base}.weight"),
                                deq,
                                candle_core::quantized::GgmlDType::Q8_0,
                                &mut packed_qmatmuls,
                                &mut packed_qmatmul_bytes,
                                &mut cpu_tensors,
                                &self.device,
                                self.compute_dtype,
                            )?;
                        }
                        for (name, tensor) in raw_tensors {
                            let handled = name.strip_suffix(".weight").map(|b| bases.contains(b)).unwrap_or(false)
                                || name.strip_suffix(".weight_scale").map(|b| bases.contains(b)).unwrap_or(false)
                                || name.starts_with("model.visual.")
                                || name.starts_with("mtp.");
                            if !handled {
                                cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                            }
                        }
                        tracing::info!(
                            "Loaded {} compressed-tensors FP8 linear layer(s) into compact Q8_0 QMatMul on {:?}.",
                            bases.len(), self.device
                        );
                    }
                    CompressedTensorsFormat::PackQuantized { bits, group_size, symmetric } => {
                        let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                        for name in raw_tensors.keys() {
                            if let Some(base) = name.strip_suffix(".weight_packed") {
                                if raw_tensors.contains_key(&format!("{base}.weight_scale")) {
                                    bases.insert(base.to_string());
                                }
                            }
                        }
                        let target_ggml = if bits >= 8 {
                            candle_core::quantized::GgmlDType::Q8_0
                        } else {
                            candle_core::quantized::GgmlDType::Q4_0
                        };
                        for base in &bases {
                            let wp = raw_tensors.get(&format!("{base}.weight_packed"))
                                .ok_or_else(|| anyhow!("compressed-tensors w4a16: missing {base}.weight_packed"))?;
                            let ws = raw_tensors.get(&format!("{base}.weight_scale"))
                                .ok_or_else(|| anyhow!("compressed-tensors w4a16: missing {base}.weight_scale"))?;
                            let wzp = raw_tensors.get(&format!("{base}.weight_zero_point"));
                            let wsh = raw_tensors.get(&format!("{base}.weight_shape"));
                            let deq = dequantize_pack_quantized_linear(
                                wp, ws, wzp, wsh, bits, group_size, symmetric, &Device::Cpu,
                            )?;
                            pack_or_dense(
                                format!("{base}.weight"),
                                deq,
                                target_ggml,
                                &mut packed_qmatmuls,
                                &mut packed_qmatmul_bytes,
                                &mut cpu_tensors,
                                &self.device,
                                self.compute_dtype,
                            )?;
                        }
                        for (name, tensor) in raw_tensors {
                            let handled = name.strip_suffix(".weight_packed").map(|b| bases.contains(b)).unwrap_or(false)
                                || name.strip_suffix(".weight_scale").map(|b| bases.contains(b)).unwrap_or(false)
                                || name.strip_suffix(".weight_zero_point").map(|b| bases.contains(b)).unwrap_or(false)
                                || name.strip_suffix(".weight_shape").map(|b| bases.contains(b)).unwrap_or(false)
                                || name.starts_with("model.visual.")
                                || name.starts_with("mtp.");
                            if !handled {
                                cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                            }
                        }
                        tracing::info!(
                            "Loaded {} compressed-tensors W{}A16 (group_size={}) linear layer(s) into compact {:?} QMatMul on {:?}.",
                            bases.len(), bits, group_size, target_ggml, self.device
                        );
                    }
                }
            } else if let Some(bnb_cfg) = bnb_quant {
                let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                for name in raw_tensors.keys() {
                    if let Some(base) = name.strip_suffix(".weight.absmax") {
                        if raw_tensors.contains_key(&format!("{base}.weight")) {
                            bases.insert(base.to_string());
                        }
                    }
                }
                for base in &bases {
                    let w_u8 = raw_tensors.get(&format!("{base}.weight"))
                        .ok_or_else(|| anyhow!("bnb: missing {base}.weight"))?;
                    let absmax = raw_tensors.get(&format!("{base}.weight.absmax"))
                        .ok_or_else(|| anyhow!("bnb: missing {base}.weight.absmax"))?;
                    let qmap = raw_tensors.get(&format!("{base}.weight.quant_map"));
                    let qs = raw_tensors.get(&format!("{base}.weight.quant_state.bitsandbytes__nf4"))
                        .or_else(|| raw_tensors.get(&format!("{base}.weight.quant_state.bitsandbytes__fp4")));
                    let n_abs = raw_tensors.get(&format!("{base}.weight.nested_absmax"));
                    let n_map = raw_tensors.get(&format!("{base}.weight.nested_quant_map"));
                    let deq = crate::loader::bnb::dequantize_bnb_4bit_linear(
                        w_u8, absmax, qmap, qs, n_abs, n_map, bnb_cfg.is_nf4, bnb_cfg.default_blocksize, &Device::Cpu,
                    )?;
                    pack_or_dense(
                        format!("{base}.weight"),
                        deq,
                        candle_core::quantized::GgmlDType::Q4_0,
                        &mut packed_qmatmuls,
                        &mut packed_qmatmul_bytes,
                        &mut cpu_tensors,
                        &self.device,
                        self.compute_dtype,
                    )?;
                }
                for (name, tensor) in raw_tensors {
                    let is_bnb_meta = bases.iter().any(|b| {
                        name == format!("{b}.weight") || name.starts_with(&format!("{b}.weight."))
                    });
                    if !is_bnb_meta {
                        cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                    }
                }
                tracing::info!(
                    "Loaded {} bitsandbytes 4-bit linear layer(s) into compact Q4_0 QMatMul on {:?}.",
                    bases.len(), self.device
                );
            } else if let Some(ms_fmt) = ms_quant {
                use crate::loader::microscaling::{
                    MicroscalingFormat, dequantize_nvfp4_linear, dequantize_mxfp4_linear,
                    dequantize_mxfp8_linear, dequantize_ternary_linear,
                };
                let target_ggml = match ms_fmt {
                    MicroscalingFormat::MxFp8 { .. } => candle_core::quantized::GgmlDType::Q8_0,
                    _ => candle_core::quantized::GgmlDType::Q4_0,
                };
                let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                for name in raw_tensors.keys() {
                    if let Some(base) = name.strip_suffix(".weight_scale") {
                        if raw_tensors.contains_key(&format!("{base}.weight")) {
                            bases.insert(base.to_string());
                        }
                    } else if matches!(ms_fmt, MicroscalingFormat::Ternary) {
                        if let Some(base) = name.strip_suffix(".weight") {
                            if raw_tensors.get(name).map(|t| t.dtype() == DType::U8 && t.rank() == 2).unwrap_or(false) {
                                bases.insert(base.to_string());
                            }
                        }
                    }
                }
                for base in &bases {
                    let w = raw_tensors.get(&format!("{base}.weight"))
                        .ok_or_else(|| anyhow!("microscaling: missing {base}.weight"))?;
                    let ws = raw_tensors.get(&format!("{base}.weight_scale"));
                    let ws2 = raw_tensors.get(&format!("{base}.weight_scale_2"));
                    let deq = match ms_fmt {
                        MicroscalingFormat::NvFp4 { block_size } => {
                            let s = ws.ok_or_else(|| anyhow!("nvfp4: missing {base}.weight_scale"))?;
                            dequantize_nvfp4_linear(w, s, ws2, block_size, &Device::Cpu)?
                        }
                        MicroscalingFormat::MxFp4 { block_size } => {
                            let s = ws.ok_or_else(|| anyhow!("mxfp4: missing {base}.weight_scale"))?;
                            dequantize_mxfp4_linear(w, s, block_size, &Device::Cpu)?
                        }
                        MicroscalingFormat::MxFp8 { block_size } => {
                            let s = ws.ok_or_else(|| anyhow!("mxfp8: missing {base}.weight_scale"))?;
                            dequantize_mxfp8_linear(w, s, block_size, &Device::Cpu)?
                        }
                        MicroscalingFormat::Ternary => {
                            dequantize_ternary_linear(w, ws, &Device::Cpu)?
                        }
                    };
                    pack_or_dense(
                        format!("{base}.weight"),
                        deq,
                        target_ggml,
                        &mut packed_qmatmuls,
                        &mut packed_qmatmul_bytes,
                        &mut cpu_tensors,
                        &self.device,
                        self.compute_dtype,
                    )?;
                }
                for (name, tensor) in raw_tensors {
                    let handled = name.strip_suffix(".weight").map(|b| bases.contains(b)).unwrap_or(false)
                        || name.strip_suffix(".weight_scale").map(|b| bases.contains(b)).unwrap_or(false)
                        || name.strip_suffix(".weight_scale_2").map(|b| bases.contains(b)).unwrap_or(false);
                    if !handled {
                        cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                    }
                }
                tracing::info!(
                    "Loaded {} {:?} linear layer(s) into compact {:?} QMatMul on {:?}.",
                    bases.len(), ms_fmt, target_ggml, self.device
                );
            } else {
                for (name, tensor) in raw_tensors {
                    cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                }
            }

            // Weight-driven zero-centered RMSNorm detection (model-agnostic: works
            // for Gemma 2/3, Qwen 3.5, and any future HF architecture that stores
            // `weight - 1` without checking model family names).
            // Standard 1-centered RMSNorm weights (even small ones like Qwen2-1.5B
            // with mean ~0.35) are strictly non-negative, whereas zero-centered
            // `(w - 1)` weights have mean < 0.5 AND negative entries (< -0.05) in
            // layer 0 or final norm. Excludes `linear_attn.norm` (always 1-centered).
            self.use_neox_rope = true;
            // Norm convention from the checkpoint's DECLARED model type, using
            // a list generated from HF transformers' own modeling code
            // (scripts/gen_norm_conventions.py): those RMSNorms compute
            // `x * (1 + w)`, i.e. store zero-centered weights. Weight
            // statistics cannot decide this (Qwen2-0.5B's plain `x * w` norms
            // have layer-0 mean 0.03 and negative entries, which a stats
            // heuristic misread as zero-centered).
            let declared_types: Vec<String> = config_value.as_ref().map(|cv| {
                [cv.get("model_type"), cv.get("text_config").and_then(|t| t.get("model_type"))]
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str())
                    .flat_map(|t| [t.to_string(), t.trim_end_matches("_text").to_string()])
                    .collect()
            }).unwrap_or_default();
            let zero_centered_norms = !will_use_aten_ir
                && declared_types
                    .iter()
                    .any(|t| crate::model::norm_conventions::ONE_PLUS_WEIGHT_NORM_MODEL_TYPES.contains(&t.as_str()));
            if zero_centered_norms {
                tracing::info!("Detected zero-centered RMSNorm weights from layer 0 stats; baking +1.0 offset once at load time.");
                for (name, tensor) in cpu_tensors.iter_mut() {
                    if name.contains("norm")
                        && !name.contains("linear_attn.norm")
                        && name.ends_with(".weight")
                        && tensor.rank() == 1
                    {
                        *tensor = tensor.affine(1.0, 1.0)?;
                    }
                }
            }

            // Sort weight names layer-wise to prioritize caching the earlier layers
            let mut names: Vec<String> = cpu_tensors.keys().cloned().collect();
            names.sort_by(|a, b| {
                let get_layer = |name: &str| -> usize {
                    if name.starts_with("model.layers.") {
                        let remain = &name["model.layers.".len()..];
                        if let Some(pos) = remain.find('.') {
                            if let Ok(idx) = remain[..pos].parse::<usize>() {
                                return idx;
                            }
                        }
                    }
                    if name == "model.embed_tokens.weight" {
                        998
                    } else {
                        999 // put other weights last
                    }
                };
                get_layer(a).cmp(&get_layer(b))
            });

            let mut simulated_used = packed_qmatmul_bytes;
            for name in names {
                if let Some(t) = cpu_tensors.remove(&name) {
                    let tensor_bytes = t.shape().elem_count() as u64 * 2;
                    if simulated_used + tensor_bytes <= self.gpu_cache_budget {
                        // Move to GPU
                        match t.to_device(&self.device) {
                            Ok(gpu_t) => {
                                weights.insert(name.clone(), gpu_t);
                                simulated_used += tensor_bytes;
                                self.gpu_cache_bytes.fetch_add(tensor_bytes, std::sync::atomic::Ordering::Relaxed);
                            }
                            Err(e) => {
                                // Not silent: a failed upload (usually VRAM
                                // exhaustion) leaves this tensor host-resident,
                                // which is correct but slow - say so.
                                tracing::warn!("weight {name}: GPU upload failed ({e}); keeping it in host RAM (slow path)");
                                weights.insert(name.clone(), t);
                            }
                        }
                    } else {
                        // Keep on CPU
                        weights.insert(name.clone(), t);
                    }
                }
            }

            meta.weight_dtype = WeightDtype::F16;
            // Defaults for safetensors path - try to read tokenizer_config.json for chat_template
            if meta.arch.is_empty() {
                meta.arch = "unknown".to_string();
            }
            if meta.chat_template.is_none() {
                // Try to load chat_template from tokenizer_config.json alongside model
                let tc_path = model_dir.join("tokenizer_config.json");
                if let Ok(tc_content) = std::fs::read_to_string(&tc_path) {
                    if let Ok(tc_json) = serde_json::from_str::<serde_json::Value>(&tc_content) {
                        if let Some(tmpl) = tc_json.get("chat_template").and_then(|v| v.as_str()) {
                            meta.chat_template = Some(tmpl.to_string());
                        }
                    }
                }
            }
            if meta.chat_template.is_none() {
                // Newer HF repos increasingly ship the template as its own
                // standalone `chat_template.jinja` file instead of nesting it
                // inside `tokenizer_config.json` (confirmed real: e.g. a real
                // `Qwen3.5-4B` checkpoint ships exactly this file). Reading
                // only the nested form silently lost the real template for
                // any such repo, falling all the way back to this codebase's
                // generic/manual chat format instead of the model's own.
                let jinja_path = model_dir.join("chat_template.jinja");
                if let Ok(tmpl) = std::fs::read_to_string(&jinja_path) {
                    if !tmpl.trim().is_empty() {
                        tracing::info!("Loaded standalone chat_template.jinja ({} bytes)", tmpl.len());
                        meta.chat_template = Some(tmpl);
                    }
                }
            }
            meta
        };

        // Build graph from ALL known weight names (dense + packed QMatMul + GGUF QTensor)
        let names: Vec<String> = if weights.is_empty() && packed_qmatmuls.is_empty() {
            quantized_weights.keys().cloned().collect()
        } else {
            let mut n: Vec<String> = weights.keys().cloned().collect();
            n.extend(packed_qmatmuls.keys().cloned());
            n
        };
        if !packed_qmatmuls.is_empty() {
            self.qmatmul_cache.lock().extend(packed_qmatmuls);
        }
        // Check for a declarative Graph IR sidecar (`graph.ir.json`) exported from
        // HF/PyTorch/ONNX, or automatically export via `scripts/export_aten_ir.py text`
        // when `LLM_USE_ATEN_IR=1` or when native `scan_tensors` does not recognize a
        // novel HF architecture. Any ATen `causal_lm` graph is fused into our native
        // `PagedAttention` + `MatMul` + `Embed` ops with zero per-model Rust code.
        let ir_dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
        let ir_path = ir_dir.join(crate::graph::GRAPH_IR_FILENAME);
        let force_aten_ir = matches!(
            std::env::var("LLM_USE_ATEN_IR").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );

        let try_auto_export_aten = |model_dir: &Path| -> Result<()> {
            let script = Path::new("scripts/export_aten_ir.py");
            if !script.exists() {
                return Err(anyhow!(
                    "cannot auto-export HF ATen IR: {} not found; run `python scripts/export_aten_ir.py text --model {}`",
                    script.display(),
                    model_dir.display()
                ));
            }
            let python = if Path::new(".venv/bin/python").exists() {
                ".venv/bin/python"
            } else {
                "python3"
            };
            println!(
                "  [aten-ir] exporting universal HF graph via `{python} scripts/export_aten_ir.py text --model {}`...",
                model_dir.display()
            );
            let status = std::process::Command::new(python)
                .arg(script)
                .arg("text")
                .arg("--model")
                .arg(model_dir)
                .status()
                .map_err(|e| anyhow!("failed to spawn {python} for ATen IR export: {e}"))?;
            if !status.success() {
                return Err(anyhow!(
                    "ATen IR export failed (exit status: {status}) for {}",
                    model_dir.display()
                ));
            }
            Ok(())
        };

        if force_aten_ir && !ir_path.exists() && !is_gguf && path.is_dir() {
            try_auto_export_aten(path)?;
        }

        let load_and_fuse_ir = |ir_file: &Path,
                                weights_map: &mut HashMap<String, Tensor>,
                                dev: &Device,
                                meta_ref: &ModelMeta|
         -> Result<ComputeGraph> {
            let consts_path = ir_file.with_file_name("graph.ir.constants.safetensors");
            if consts_path.exists() {
                // Load on the host first: a large lifted constant is usually a
                // copy of a checkpoint tensor (tied weights an exporter could
                // not name-match). A bit-identical checkpoint tensor (after
                // casting the constant to its dtype) is aliased instead, so
                // the copy never reaches device memory. Small constants
                // (scales, inv_freq) move to the device as-is.
                let consts = crate::loader::safetensors::load_filtered(&consts_path, &Device::Cpu, |_| true)
                    .map_err(|e| anyhow!("loading IR constants {}: {e}", consts_path.display()))?;
                for (k, v) in consts {
                    let mut aliased = None;
                    if v.elem_count() >= 1 << 16 {
                        for (name, w) in weights_map.iter() {
                            if name != &k && w.dims() == v.dims() && w.dtype() != DType::U8 {
                                let same = v
                                    .to_dtype(w.dtype())
                                    .and_then(|c| c.eq(&w.to_device(&Device::Cpu)?))
                                    .and_then(|m| m.to_dtype(DType::F32)?.min_all()?.to_scalar::<f32>())
                                    .map(|m| m == 1.0)
                                    .unwrap_or(false);
                                if same {
                                    aliased = Some((name.clone(), w.clone()));
                                    break;
                                }
                            }
                        }
                    }
                    match aliased {
                        Some((src, w)) => {
                            println!("  [aten-ir] constant {k} is a copy of checkpoint tensor {src}: aliased (saves {:.2} GiB)",
                                (v.elem_count() * v.dtype().size_in_bytes()) as f64 / (1u64 << 30) as f64);
                            weights_map.insert(k, w);
                        }
                        None => {
                            weights_map.insert(k, v.to_device(dev)?);
                        }
                    }
                }
            }
            let mut ir = crate::graph::GraphIr::from_file(ir_file)?;
            let stats = crate::graph::aten_fuse::fuse_causal_lm(&mut ir, meta_ref);
            if stats.sdpa_fused > 0 || stats.matmul_fused > 0 {
                println!(
                    "  [aten-ir] fused universal HF graph '{}': {} -> {} ops ({} PagedAttention, {} SSM primitives, {} RoPE, {} MatMul, {} RMSNorm, {} LayerNorm, {} SiLU, {} GeLU, {} Embed)",
                    ir.model_type, stats.ops_before, stats.ops_after, stats.sdpa_fused, stats.ssm_primitives_fused, stats.rope_fused, stats.matmul_fused, stats.rmsnorm_fused, stats.layernorm_fused, stats.silu_fused, stats.gelu_fused, stats.embed_fused
                );
                if std::env::var_os("LLM_ATEN_FUSE_REPORT").is_some() && !stats.unfused_aten_counts.is_empty() {
                    println!("  [aten-ir] remaining unfused ATen ops: {:?}", stats.unfused_aten_counts);
                }
            }
            tracing::info!(
                "Loaded declarative Graph IR from {} (model_type='{}', task='{}', {} operators)",
                ir_file.display(), ir.model_type, ir.task, ir.graph.ops.len()
            );
            Ok(ir.graph)
        };

        let graph = if ir_path.exists() {
            load_and_fuse_ir(&ir_path, &mut weights, &self.device, &meta)?
        } else {
            match scan_tensors(&names) {
                Ok(group) => {
                    let g = build_graph(&meta, &group);
                    tracing::info!("Compute graph built: {} operators", g.ops.len());
                    g
                }
                Err(scan_err) if !is_gguf && path.is_dir() => {
                    tracing::warn!(
                        "Native graph scanner did not recognize {} ({scan_err}); falling back to universal HF ATen IR export",
                        path.display()
                    );
                    try_auto_export_aten(path)?;
                    load_and_fuse_ir(&ir_path, &mut weights, &self.device, &meta)?
                }
                Err(scan_err) => return Err(scan_err),
            }
        };
        let mut graph = graph;
        let n_fused = crate::graph::fuse::fuse_elementwise(&mut graph);
        if n_fused > 0 {
            tracing::info!("Fused {n_fused} elementwise blocks (gated activation / residual+RMSNorm)");
        }

        // Pre-transpose dense MatMul weights ONCE here, at load time, instead of
        // redoing `transpose(0, 1)?.contiguous()?` on every forward call (every
        // layer, every decode step). Only applies to the dense-weight path
        // (`weights` non-empty - plain HF safetensors, and AWQ/GPTQ/MLX
        // dequantized weights, none of which go through GGUF's `qmatmul_cache`,
        // which is already pre-prepared once at load by construction). Found
        // while investigating decode throughput far below the GGUF/qmatmul
        // path's numbers on the same CUDA hardware for a real Qwen2-1.5B
        // checkpoint. Keeps the original dtype (no F32 upcast here) so this
        // doesn't change steady-state VRAM usage or the `gpu_cache_budget`
        // device-placement decision above, which already ran against the
        // original (smaller, non-transposed) tensor sizes - transpose+
        // contiguous is a reshuffle, not a resize.
        //
        // Tied embeddings need care: a tied model's `Operator::MatMul` weight
        // name is the literal string `"lm_head.weight"`, which usually has NO
        // tensor of that exact name in the checkpoint - `WeightStore::get`
        // resolves it at lookup time via an alias fallback to
        // `model.embed_tokens.weight` (see `weights.rs`). That same
        // `model.embed_tokens.weight` tensor is ALSO the source for
        // `Operator::Embed`'s row-lookup, which needs its original
        // `[vocab_size, hidden_size]` orientation intact - transposing it in
        // place would silently break embedding lookup. So: a name also used
        // by `Operator::Embed` is left untouched here (the forward-pass
        // MatMul branch below falls back to its own transpose for exactly
        // this case); any OTHER matmul weight not found directly under its
        // own name is assumed to be this tied-alias case, and gets a
        // SEPARATE transposed entry materialized under the alias name,
        // leaving the original (aliased-to) tensor untouched.
        if let Some(rf) = config_rope_freqs.take() {
            weights.entry("rope_freqs.weight".to_string()).or_insert(rf);
        }
        self.inv_freq_cache.lock().clear();
        // Hardware-aware dense matmul dtype (see `matmul_dtype`).
        self.matmul_dtype = if self.device.is_cpu() || std::env::var("LLM_MATMUL_DTYPE").as_deref() == Ok("f32") {
            DType::F32
        } else {
            probe_bf16_matmul(&self.device)
        };
        if self.matmul_dtype == DType::BF16 {
            println!("  [matmul] device supports BF16 GEMM: dense weights in BF16 (F32 accumulate/outputs)");
            // Unquantized GGUF tensors (F32/F16/BF16) arrive as QMatMul::Tensor
            // in F32; move them to the dense BF16 path instead.
            let mut cache = self.qmatmul_cache.lock();
            let dense: Vec<String> = cache
                .iter()
                .filter(|(_, q)| !matches!(q, candle_core::quantized::QMatMul::QTensor(_)))
                .map(|(k, _)| k.clone())
                .collect();
            for name in dense {
                if let Some(q) = cache.remove(&name) {
                    let t = match q {
                        candle_core::quantized::QMatMul::Tensor(t) | candle_core::quantized::QMatMul::TensorF16(t) => t,
                        candle_core::quantized::QMatMul::QTensor(_) => continue,
                    };
                    weights.insert(name, t);
                }
            }
        }
        if !weights.is_empty() {
            let matmul_weight_names: std::collections::HashSet<String> = graph
                .ops
                .iter()
                .filter_map(|op| match op {
                    Operator::MatMul { weight, .. } => Some(weight.clone()),
                    _ => None,
                })
                .collect();
            let embed_weight_names: std::collections::HashSet<String> = graph
                .ops
                .iter()
                .filter_map(|op| match op {
                    Operator::Embed { weight, .. } => Some(weight.clone()),
                    _ => None,
                })
                .collect();
            let qm_keys: std::collections::HashSet<String> = self.qmatmul_cache.lock().keys().cloned().collect();
            let mut pretransposed = std::collections::HashSet::new();
            for name in &matmul_weight_names {
                if embed_weight_names.contains(name) || qm_keys.contains(name) {
                    continue;
                }
                if let Some(w) = weights.get(name) {
                    if w.rank() == 2 {
                        let prepared = w.transpose(0, 1)?.contiguous()?;
                        // Native F16/BF16 stay as-is (converting F16 -> BF16 drops 3
                        // mantissa bits and measurably changes outputs); only F32
                        // checkpoints are narrowed, to the device's matmul dtype.
                        let prepared = if !self.device.is_cpu() && prepared.dtype() == DType::F32 {
                            prepared.to_dtype(self.matmul_dtype)?
                        } else {
                            prepared
                        };
                        weights.insert(name.clone(), prepared);
                        pretransposed.insert(name.clone());
                    }
                } else if name == "lm_head.weight" || name == "output.weight" {
                    for candidate in &["token_embd.weight", "model.embed_tokens.weight", "lm_head.weight", "output.weight"] {
                        if let Some(w) = weights.get(*candidate) {
                            if w.rank() == 2 {
                                // When quantized weights are active, pack tied `lm_head` into compact
                                // Q8_0 QMatMul instead of duplicating a 1.3 GB transposed F16 copy.
                                if !qm_keys.is_empty() && !self.explicit_dequantize {
                                    if let Some((qm, _)) = crate::backends::linear::pack_dense_to_qmatmul(
                                        w,
                                        candle_core::quantized::GgmlDType::Q8_0,
                                        &self.device,
                                    )? {
                                        self.qmatmul_cache.lock().insert(name.clone(), qm);
                                        break;
                                    }
                                }
                                let prepared = w.transpose(0, 1)?.contiguous()?;
                                weights.insert(name.clone(), prepared);
                                pretransposed.insert(name.clone());
                            }
                            break;
                        }
                    }
                }
            }
            self.pretransposed_matmul_weights = pretransposed;

            // Tied embedding tables double as dense matmul weights: store them
            // once in the matmul dtype (same size for F16 <-> BF16) so neither
            // the lookup nor the LM head converts them per step.
            if !self.device.is_cpu() {
                let mm_dt = self.matmul_dtype;
                for name in matmul_weight_names.intersection(&embed_weight_names) {
                    if let Some(w) = weights.get(name) {
                        if w.dtype() == DType::F32 {
                            let c = w.to_dtype(native_half_dtype(w, mm_dt)?)?;
                            weights.insert(name.clone(), c);
                        }
                    }
                    let mut dq = self.deq_cache.lock();
                    if let Some(w) = dq.get(name) {
                        if w.dtype() == DType::F32 {
                            let c = w.to_dtype(native_half_dtype(w, mm_dt)?)?;
                            dq.insert(name.clone(), c);
                        }
                    }
                }
            }
        }

        let kv_cache = RawKvCache::new();

        // KV pools exist only for layers whose attention owns a cache.
        let mut kv_layers: Vec<usize> = graph
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::PagedAttention { layer_idx, .. } => Some(if meta.is_kv_shared(*layer_idx) {
                    meta.get_kv_source_layer(*layer_idx)
                } else {
                    *layer_idx
                }),
                _ => None,
            })
            .collect();
        kv_layers.sort_unstable();
        kv_layers.dedup();
        let head_dims: Vec<usize> = kv_layers.iter().map(|&l| meta.get_head_dim(l)).collect();
        let half_ok = matches!(self.compute_dtype, DType::F16 | DType::BF16);
        let kv_dtype = match std::env::var("LLM_KV_DTYPE").as_deref() {
            Ok("q8") | Ok("Q8") => KvDtype::Q8,
            Ok("q4") | Ok("Q4") => KvDtype::Q4,
            Ok("f16") | Ok("F16") | Ok("bf16") | Ok("BF16") => KvDtype::F16,
            // Default `auto`: int8 pages when the F16 cache would not fit.
            _ => {
                let q8_ok = half_ok && flash_paged::paged_eligible(KvDtype::Q8, &self.device, head_dims.iter().copied());
                if q8_ok && auto_kv_wants_q8(&self.device, &meta, &kv_layers) {
                    KvDtype::Q8
                } else {
                    KvDtype::F16
                }
            }
        };
        self.use_paged_kv = half_ok && flash_paged::paged_eligible(kv_dtype, &self.device, head_dims.iter().copied());
        if kv_dtype == KvDtype::Q8 && !self.use_paged_kv && !self.device.is_cpu() {
            tracing::info!("int8 KV requested without paged KV support on this device; using the block-store Q8 path");
        }
        self.kv_layers = kv_layers;
        self.paged_kv_pools.lock().clear();
        self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.decode_graphs.lock().clear();
        if !self.device.is_cpu() {
            *self.one_f32.lock() = Tensor::new(1.0f32, &self.device).ok();
        }
        if self.use_paged_kv {
            println!(
                "  [kv] paged KV cache: {}-token pages, {} pages, {} attention layers",
                flash_paged::PAGED_BLOCK_SIZE,
                if kv_dtype == KvDtype::Q8 { "int8" } else { "F16/BF16" },
                self.kv_layers.len()
            );
        }
        self.kv_config = KvCacheConfig {
            n_layers: meta.n_layers,
            n_kv_heads: meta.n_kv_heads,
            head_dim: meta.head_dim,
            block_size: if self.use_paged_kv { flash_paged::PAGED_BLOCK_SIZE } else { 16 },
            dtype: kv_dtype,
        };

        self.weights = weights;
        self.quantized_weights = quantized_weights;
        log_weight_placement(&self.weights, &self.device);
        self.graph = Some(graph);
        *self.evict_plan.lock() = std::sync::Arc::new(Vec::new());
        self.norm_w_cache.lock().clear();
        self.meta = Some(meta.clone());
        self.kv_cache = Some(Mutex::new(kv_cache));

        // Eagerly pre-dequantize all weights in parallel/sequence into deq_cache to eliminate TTFT latency
        if !self.quantized_weights.is_empty() {
            if self.explicit_dequantize {
                println!("Eagerly dequantizing and caching {} GGUF weights...", self.quantized_weights.len());
                let mut local_cache = HashMap::new();
                let mut simulated_used = 0u64;
                
                // Sort weight names layer-wise to prioritize caching the earlier layers
                let mut names: Vec<String> = self.quantized_weights.keys().cloned().collect();
                names.sort_by(|a, b| {
                    let get_layer = |name: &str| -> usize {
                        if name.starts_with("model.layers.") {
                            let remain = &name["model.layers.".len()..];
                            if let Some(pos) = remain.find('.') {
                                if let Ok(idx) = remain[..pos].parse::<usize>() {
                                    return idx;
                                }
                            }
                        }
                        if name == "model.embed_tokens.weight" {
                            0
                        } else {
                            999 // put other weights (like lm_head or output norm) last
                        }
                    };
                    get_layer(a).cmp(&get_layer(b))
                });

                for name in &names {
                    if let Some(qt) = self.quantized_weights.get(name) {
                        let tensor_bytes = qt.shape().elem_count() as u64 * 2;
                        if simulated_used + tensor_bytes <= self.gpu_cache_budget {
                            simulated_used += tensor_bytes;
                            if let Err(e) = self.get_weight(name, &mut local_cache) {
                                println!("Warning: Eager dequantize failed for {}: {:?}", name, e);
                                // Fallback to CPU dequantize if GPU fails
                                if let Ok(t) = qt.dequantize(&Device::Cpu) {
                                    if let Ok(t) = t.to_dtype(self.compute_dtype) {
                                        local_cache.insert(name.clone(), t);
                                    }
                                }
                            }
                        } else {
                            // Dequantize to CPU directly for offloaded weights (never touch GPU)
                            if let Ok(t) = qt.dequantize(&Device::Cpu) {
                                if let Ok(t) = t.to_dtype(self.compute_dtype) {
                                    local_cache.insert(name.clone(), t);
                                }
                            } else {
                                println!("Warning: Eager CPU dequantize failed for {}", name);
                            }
                        }
                    }
                }
                println!("Eager dequantization loop done. local_cache len: {}. model.embed_tokens.weight cached: {}", local_cache.len(), local_cache.contains_key("model.embed_tokens.weight"));
                // Now transfer all local_cache entries to the Mutex deq_cache
                { let mut cache = self.deq_cache.lock();
                    *cache = local_cache.clone();
                }
                
                let mut gpu_count = 0;
                let mut gpu_bytes = 0u64;
                let mut cpu_count = 0;
                let mut cpu_bytes = 0u64;

                for tensor in local_cache.values() {
                    let bytes = tensor.shape().elem_count() as u64 * 2; // F16 = 2 bytes
                    if !tensor.device().is_cpu() {
                        gpu_count += 1;
                        gpu_bytes += bytes;
                    } else {
                        cpu_count += 1;
                        cpu_bytes += bytes;
                    }
                }

                println!("Eager dequantization finished.");
                println!("  - GPU (CUDA): {} weights ({:.2} GB / {:.2} MB)", gpu_count, gpu_bytes as f64 / 1e9, gpu_bytes as f64 / (1024.0 * 1024.0));
                println!("  - CPU (Offloaded): {} weights ({:.2} GB / {:.2} MB)", cpu_count, cpu_bytes as f64 / 1e9, cpu_bytes as f64 / (1024.0 * 1024.0));
                if cpu_count > 0 {
                    println!("Note: Model is not fully loadable on CUDA. Offloaded {:.1}% of weights to CPU.", (cpu_count as f64 / (gpu_count + cpu_count) as f64) * 100.0);
                } else {
                    println!("Success: Model is fully loaded on CUDA.");
                }
            } else {
                println!("Eagerly caching quantized weights and dequantizing embedding/norm weights...");
                let mut local_deq = HashMap::new();
                let mut local_qmatmul = HashMap::new();
                
                let keys: Vec<String> = self.quantized_weights.keys().cloned().collect();
                for name in keys {
                    if let Some(qt) = self.quantized_weights.remove(&name) {
                        let name_lower = name.to_lowercase();
                        let is_embedding = name_lower.contains("embed") || name_lower.contains("embd");
                        let is_non_matmul = is_embedding
                            || name_lower.contains("norm") 
                            || name_lower.contains("bias") 
                            || name_lower.contains("scale")
                            || name_lower.contains("freq")
                            || name_lower.contains("rotors")
                            || name_lower.contains("rot")
                            || name_lower.contains("ssm_conv1d")
                            || name_lower.ends_with("ssm_a")
                            || name_lower.ends_with("ssm_d");

                        if is_non_matmul {
                            let target_dev = qt.device().clone();
                            let deq_res = qt.dequantize(&target_dev).or_else(|_| {
                                if !target_dev.is_cpu() {
                                    qt.dequantize(&Device::Cpu)
                                } else {
                                    Err(candle_core::Error::Msg("CPU dequantize failed".to_string()))
                                }
                            });
                            match deq_res {
                                Ok(t) => {
                                    local_deq.insert(name.clone(), t);
                                }
                                Err(e) => {
                                    println!("Error: Failed to dequantize tensor {}: {:?}", name, e);
                                    self.quantized_weights.insert(name, qt);
                                }
                            }
                        } else {
                            // QMatMul requires a 2D matrix weight. On CUDA, candle-core's
                            // quantized matmul (MMQ) kernels can produce NaN when `out_dim`
                            // (rows) is not a multiple of 32 (e.g. Granite vocab_size=49156,
                            // GPT-2 50257, or models with added special tokens). Dequantize
                            // such unaligned matrices to dense tensors automatically so they
                            // run accurately on CUDA without NaN.
                            let dims = qt.shape().dims();
                            let unaligned_cuda_qmatmul = !qt.device().is_cpu()
                                && dims.len() == 2
                                && (dims[0] % 32 != 0 || dims[1] % 32 != 0);
                            if unaligned_cuda_qmatmul {
                                tracing::info!(
                                    "Dequantizing unaligned CUDA tensor {} ({:?}, {:?}) to dense tensor to avoid MMQ alignment NaN.",
                                    name, dims, qt.dtype()
                                );
                                match qt.dequantize(&qt.device()) {
                                    Ok(t) => { local_deq.insert(name.clone(), t); }
                                    Err(e) => {
                                        tracing::warn!("Failed to dequantize unaligned tensor {}: {:?}", name, e);
                                        self.quantized_weights.insert(name, qt);
                                    }
                                }
                            } else if dims.len() == 2 {
                                match QMatMul::from_arc(std::sync::Arc::new(qt)) {
                                    Ok(qmatmul) => {
                                        local_qmatmul.insert(name.clone(), qmatmul);
                                    }
                                    Err(e) => {
                                        tracing::warn!("QMatMul::from_arc failed for {}: {:?}", name, e);
                                    }
                                }
                            } else {
                                self.quantized_weights.insert(name, qt);
                            }
                        }
                    }
                }
                { let mut cache = self.deq_cache.lock();
                    *cache = local_deq;
                }
                { let mut cache = self.qmatmul_cache.lock();
                    *cache = local_qmatmul;
                }
                let gpu_deq_bytes = self.deq_cache.lock().values().map(|t| t.shape().elem_count() as u64 * 2).sum::<u64>();
                println!("Quantized weight loading finished.");
                println!("  - Cached standard GPU/device tensors (embed/norm): {} weights ({:.2} MB)", 
                         self.deq_cache.lock().len(), 
                         gpu_deq_bytes as f64 / (1024.0 * 1024.0));
                println!("  - Cached QMatMul layers: {} weights", self.qmatmul_cache.lock().len());
                self.densify_unquantized_matmuls()?;
                self.prepare_moe_experts()?;
            }
        }

        self.upload_vulkan_weights()?;

        // Model-agnostic CUDA graph eligibility: decided AFTER weight loading/dequant
        // purely from op structure and weight device placement (zero model-name checks).
        let (main_embed_on_gpu, ple_on_gpu) = if let Some(ref g) = self.graph {
            let mut tmp = self.deq_cache.lock().clone();
            // Every lookup table must be device-resident (a host-resident
            // one, e.g. a large per-layer table kept in RAM, does a host copy).
            let emb_names: Vec<&str> = g.ops.iter().filter_map(|op| match op {
                Operator::Embed { weight, .. } => Some(weight.as_str()),
                _ => None,
            }).collect();
            let ple_name = g.ops.iter().find_map(|op| match op {
                Operator::PleInput { per_layer_token_embd, .. } => Some(per_layer_token_embd.as_str()),
                _ => None,
            });
            let main_ok = !emb_names.is_empty()
                && emb_names.iter().all(|n| self.get_weight(n, &mut tmp).map(|t| !t.device().is_cpu()).unwrap_or(false));
            let ple_ok = match ple_name {
                Some(n) => self.get_weight(n, &mut tmp).map(|t| !t.device().is_cpu()).unwrap_or(false),
                None => true,
            };
            (main_ok, ple_ok)
        } else {
            (false, false)
        };
        let op_ok = self.graph.as_ref().map(|g| self.op_capture_residency(g)).unwrap_or_default();
        self.has_ssm_ops = self
            .graph
            .as_ref()
            .is_some_and(crate::backends::cuda_graph::graph_has_ssm_ops);
        // Graphs holding recurrent-state (SSM / DeltaNet) ops: measured on
        // Qwen3.5-4B (RTX 2000 Ada 8 GB) that capture gains ~5% at 1-2
        // sequences but the captured graphs' memory is not reclaimed under
        // sustained mixed load (OOM at 32+), while eager decode is clean at
        // 64. Decided by op type, not model; LLM_CUDA_GRAPH=1 forces capture.
        let ssm_graphs_ok = !self.has_ssm_ops || std::env::var("LLM_CUDA_GRAPH").as_deref() == Ok("1");
        if !ssm_graphs_ok && crate::backends::cuda_graph::is_enabled() {
            println!("  [cuda-graph] disabled for recurrent-state graphs (eager decode; LLM_CUDA_GRAPH=1 to force)");
        }
        self.cuda_graph_eligible = crate::backends::cuda_graph::is_enabled()
            && ssm_graphs_ok
            && self.use_paged_kv
            && self.graph.as_ref().is_some_and(|g| {
                crate::backends::cuda_graph::graph_ops_capture_safe(g, main_embed_on_gpu, ple_on_gpu, &op_ok)
            });
        self.cuda_graph_segments.clear();
        if self.cuda_graph_eligible {
            println!("  [cuda-graph] decode graph capture enabled (auto per batch/context bucket)");
        } else if crate::backends::cuda_graph::is_enabled() && ssm_graphs_ok && self.use_paged_kv {
            if let Some(ref g) = self.graph {
                let segs = crate::backends::cuda_graph::partition_graph_segments(
                    g,
                    main_embed_on_gpu,
                    ple_on_gpu,
                    &op_ok,
                );
                let captured_segs = segs
                    .iter()
                    .filter(|s| matches!(s, crate::backends::cuda_graph::ExecSegment::CaptureSafe { .. }))
                    .count();
                let captured_ops: usize = segs
                    .iter()
                    .map(|s| match s {
                        crate::backends::cuda_graph::ExecSegment::CaptureSafe { start_op, end_op, .. } => {
                            end_op - start_op
                        }
                        crate::backends::cuda_graph::ExecSegment::Eager { .. } => 0,
                    })
                    .sum();
                if captured_segs > 0 {
                    println!(
                        "  [cuda-graph] piecewise decode capture enabled ({captured_segs} graph segment(s), {captured_ops}/{} ops)",
                        g.ops.len()
                    );
                    self.cuda_graph_segments = segs;
                }
            }
        }

        let custom_mmproj = self.custom_mmproj_path.clone();

        // Media encoders: probe each once on the HOST to measure how many
        // embeddings one image / audio clip becomes (callers size prompt
        // placeholder runs from these numbers, so they never drift from what
        // the encoder emits), then drop it. The device copy loads lazily on
        // the first request carrying that media type, so text-only serving
        // spends no device memory on media towers. LLM_EAGER_MEDIA=1 loads
        // them onto the device now instead.
        //
        // An encoder that cannot run its probe is DISABLED, not fatal: the
        // text model still serves and a request attaching that media type
        // gets an explicit "this model does not accept image/audio input".
        let eager_media = matches!(std::env::var("LLM_EAGER_MEDIA").as_deref(), Ok("1") | Ok("true"));
        let media_path = || {
            custom_mmproj.clone().unwrap_or_else(|| {
                if is_gguf {
                    find_mmproj_path(path).unwrap_or_else(|| path.to_path_buf())
                } else {
                    path.to_path_buf()
                }
            })
        };
        self.vision_src = None;
        self.audio_src = None;
        *self.vision_encoder.lock() = None;
        *self.audio_encoder.lock() = None;
        // Media can only reach the model through the graph's splice ops. A
        // graph without them (e.g. a text-only ATen export, which does not
        // contain the HF media merge) cannot consume images/audio: skip the
        // encoders and let requests carrying media fail explicitly instead
        // of silently ignoring the attachment.
        let (graph_takes_images, graph_takes_audio) = self.graph.as_ref().map_or((false, false), |g| {
            (
                g.ops.iter().any(|o| matches!(o, Operator::SpliceTensors { .. })),
                g.ops.iter().any(|o| matches!(o, Operator::SpliceAudioTensors { .. })),
            )
        });
        for (has, takes, kind) in [
            (&mut meta.has_vision_encoder, graph_takes_images, "image"),
            (&mut meta.has_audio_encoder, graph_takes_audio, "audio"),
        ] {
            if *has && !takes {
                println!("  [mmproj] {kind} input not available: this graph has no media splice (text-only export); requests with {kind}s are rejected");
                *has = false;
            }
        }
        if meta.has_vision_encoder {
            let vision_path = media_path();
            let probe_on = |d: &Device| -> Result<usize> {
                let enc = VisionEncoder::load(&vision_path, d)?;
                let dt = if d.is_cpu() { DType::F32 } else { self.compute_dtype };
                let px = Tensor::zeros((1, 3, enc.image_size, enc.image_size), dt, d)?;
                let n = enc.encode(&px)?.dim(1)?;
                d.synchronize()?;
                Ok(n)
            };
            // On the device while it is still empty (fast); the encoder is
            // dropped right after. The host probe only measures, it never
            // serves requests - those always run on the compute device.
            // Retry on the host only when the device lacked memory; any other
            // failure (unsupported weights, ...) would fail there too.
            let probe = probe_on(&dev).or_else(|e| {
                if format!("{e:?}").contains("OUT_OF_MEMORY") {
                    tracing::info!("vision probe ran out of device memory; measuring on the host");
                    probe_on(&Device::Cpu)
                } else {
                    Err(e)
                }
            });
            match probe {
                Ok(n) => {
                    println!("  [mmproj] vision encoder: one image = {n} embeddings (loads onto the device on first image)");
                    meta.image_token_count = Some(n);
                    self.vision_src = Some(vision_path.clone());
                    if eager_media {
                        *self.vision_encoder.lock() = Some(std::sync::Arc::new(VisionEncoder::load(&vision_path, &dev)?));
                    }
                }
                Err(e) => {
                    tracing::warn!("vision encoder failed its load-time probe; image input DISABLED: {e:#}");
                    println!("  [mmproj] vision encoder DISABLED (probe failed: {e:#})");
                }
            }
        }
        if meta.has_audio_encoder {
            let audio_path = media_path();
            let probe_on = |d: &Device| -> Result<usize> {
                let enc = AudioEncoder::load(&audio_path, d)?;
                let dt = if d.is_cpu() { DType::F32 } else { self.compute_dtype };
                let wav = crate::types::MediaSource::Bytes(silent_wav_16k(16_000).into());
                let (mel, valid) = crate::backends::audio::load_audio(&wav, d, enc.architecture)?;
                let n = enc.encode(&mel.to_dtype(dt)?, valid)?.dim(1)?;
                d.synchronize()?;
                Ok(n)
            };
            // Retry on the host only when the device lacked memory; any other
            // failure (unsupported weights, ...) would fail there too.
            let probe = probe_on(&dev).or_else(|e| {
                if format!("{e:?}").contains("OUT_OF_MEMORY") {
                    tracing::info!("audio probe ran out of device memory; measuring on the host");
                    probe_on(&Device::Cpu)
                } else {
                    Err(e)
                }
            });
            match probe {
                Ok(n) => {
                    println!("  [mmproj] audio encoder: one clip = {n} embeddings (loads onto the device on first clip)");
                    meta.audio_token_count = Some(n);
                    self.audio_src = Some(audio_path.clone());
                    if eager_media {
                        *self.audio_encoder.lock() = Some(std::sync::Arc::new(AudioEncoder::load(&audio_path, &dev)?));
                    }
                }
                Err(e) => {
                    tracing::warn!("audio encoder failed its load-time probe; audio input DISABLED: {e:#}");
                    println!("  [mmproj] audio encoder DISABLED (probe failed: {e:#})");
                }
            }
        }
        // Media availability/counts were settled above.
        self.meta = Some(meta.clone());

        Ok(meta)
    }

    fn forward_pass(&self, batch: &BatchInput) -> Result<BatchOutput> {
        // SSM state pools replaced by growth stay alive until queued device
        // work is done; free them (and graphs captured against them) now.
        let retired = self.ssm_pool.lock().take_retired();
        if !retired.is_empty() {
            self.device.synchronize()?;
            drop(retired);
            self.decode_graphs.lock().clear();
            self.segment_graphs.lock().clear();
            crate::backends::cuda_graph::trim_graph_memory(&self.device);
        }
        // quant-performance-plan.md Phase 1.1: coarse wall-clock breakdown of
        // one forward_pass call (covers both prefill and decode - they share
        // this same code path, see the packed-batch comment below), gated
        // behind an env var so this instrumentation carries zero cost by
        // default. Buckets operator execution time by category rather than
        // timing every individual `Operator` variant, since that would mean
        // invasively wrapping every match arm; this still answers Phase 1.1's
        // question ("what fraction of a step is kernel time vs everything
        // else") without changing any actual execution logic.
        let profile_step = std::env::var("LLM_PROFILE_STEP").is_ok();
        let profile_t_entry = Instant::now();
        let mut profile_stage_times: HashMap<&'static str, Duration> = HashMap::new();
        if batch.seq_ids.is_empty() {
            return Err(anyhow!("empty batch: seq_ids is empty"));
        }
        // Validate the packed (varlen) batch shape up-front, before touching any
        // model state: `cu_seqlens` must have exactly one more entry than
        // `seq_ids` (N sequence boundaries for N sequences), and its last entry
        // must equal the total token count — otherwise the per-sequence slicing
        // done throughout this function (RoPE position ids, PagedAttention's
        // token-axis narrowing, next-token logit extraction) would silently read
        // out-of-range or mis-attributed data instead of erroring.
        let num_seqs = batch.seq_ids.len();
        let total_tokens = batch.token_ids.len();
        if batch.cu_seqlens.len() != num_seqs + 1 {
            return Err(anyhow!(
                "forward_pass: cu_seqlens length {} does not match seq_ids length {} + 1",
                batch.cu_seqlens.len(), num_seqs
            ));
        }
        if batch.cu_seqlens.last().copied() != Some(total_tokens as u32) {
            return Err(anyhow!(
                "forward_pass: cu_seqlens last entry ({:?}) does not match total token count ({})",
                batch.cu_seqlens.last(), total_tokens
            ));
        }
        let graph = self.graph.as_ref().ok_or_else(|| anyhow!("Compute graph not built"))?;
        let meta = self.meta.as_ref().ok_or_else(|| anyhow!("Model metadata not loaded"))?;
        // HF Gemma's `(1 + weight)` RMSNorm offset is baked into weights once at
        // load time, so `forward_pass` has zero `is_gemma` branches.
        let is_gemma_hf = false;
        let kv_cache_mutex = self.kv_cache.as_ref().ok_or_else(|| anyhow!("KV Cache not initialized"))?;
        let mut kv_cache = kv_cache_mutex.lock();

        if tracing::enabled!(tracing::Level::TRACE)
            && batch.seq_ids[0] == 1
            && kv_cache.get_seq_len(batch.seq_ids[0]) == 0
        {
            for (idx, op) in graph.ops.iter().enumerate().take(60) {
                tracing::trace!("Graph OP idx={}: {:?}", idx, op);
            }
        }

        // Create a local clone of the deq_cache to avoid lock contention on every weight resolution
        let mut local_cache = {
            let cache = self.deq_cache.lock();
            cache.clone()
        };

        let dev = self.device.clone();

        // Per-sequence media (prefill only). Validated up front so a request
        // carrying an image for a model without a vision encoder fails with a
        // clear message instead of silently generating text-only output.
        if !batch.media.is_empty() && batch.media.len() != num_seqs {
            return Err(anyhow!(
                "BatchInput.media has {} entries but the batch has {} sequences",
                batch.media.len(), num_seqs
            ));
        }
        let mut image_seqs: Vec<(usize, &[crate::types::MediaSource])> = Vec::new();
        let mut audio_seqs: Vec<(usize, &[crate::types::MediaSource])> = Vec::new();
        for (i, m) in batch.media.iter().enumerate() {
            if !batch.is_prefill.get(i).copied().unwrap_or(false) {
                continue;
            }
            if !m.images.is_empty() {
                if !meta.has_vision_encoder || self.vision_src.is_none() {
                    return Err(anyhow!(
                        "sequence {} has {} image(s) attached but this model has no loaded vision \
                         encoder (pass the matching mmproj / use a vision-capable checkpoint)",
                        batch.seq_ids[i], m.images.len()
                    ));
                }
                image_seqs.push((i, &m.images));
            }
            if !m.audio.is_empty() {
                if !meta.has_audio_encoder || self.audio_src.is_none() {
                    return Err(anyhow!(
                        "sequence {} has {} audio clip(s) attached but this model has no loaded \
                         audio encoder",
                        batch.seq_ids[i], m.audio.len()
                    ));
                }
                audio_seqs.push((i, &m.audio));
            }
        }
        let media_pre_divide = match meta.embed_scale {
            Some(s) if meta.ple_dim.is_none() && crate::types::is_gemma_arch(&meta.arch, &[]) => Some(s),
            _ => None,
        };

        // Per-op lists of activations whose last use is that op (frees VRAM
        // as early as possible). The graph is fixed after load, so this is
        // computed once, not rebuilt and rescanned on every token.
        let evict_plan = {
            let mut plan = self.evict_plan.lock();
            if plan.len() != graph.ops.len() {
                let mut last_use: HashMap<String, usize> = HashMap::new();
                for (idx, op) in graph.ops.iter().enumerate() {
                    for input in op.input_names() {
                        last_use.insert(input, idx);
                    }
                }
                let mut p: Vec<Vec<String>> = vec![Vec::new(); graph.ops.len()];
                for (name, idx) in last_use {
                    if name != "logits" {
                        p[idx].push(name);
                    }
                }
                *plan = std::sync::Arc::new(p);
            }
            plan.clone()
        };

        let compiled_qmatmul = {
            let mut plan = self.compiled_qmatmul.lock();
            if plan.len() != graph.ops.len() {
                let cache = self.qmatmul_cache.lock();
                let mut v: Vec<Option<candle_core::quantized::QMatMul>> = Vec::with_capacity(graph.ops.len());
                for op in &graph.ops {
                    if !self.explicit_dequantize {
                        if let Operator::MatMul { weight, .. } = op {
                            v.push(cache.get(weight).cloned());
                            continue;
                        }
                    }
                    v.push(None);
                }
                *plan = std::sync::Arc::new(v);
            }
            plan.clone()
        };
        let one_f32: Option<Tensor> = self.one_f32.lock().clone();

        if profile_step {
            profile_stage_times.insert("00_setup_before_op_loop", profile_t_entry.elapsed());
        }
        let profile_t_op_loop_start = Instant::now();

        static DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut dump_acts: Option<(Vec<String>, HashMap<String, Tensor>)> = match std::env::var("LLM_DUMP_ACTS") {
            Ok(_) if !DUMPED.swap(true, std::sync::atomic::Ordering::SeqCst) => Some((
                std::env::var("LLM_DUMP_MATCH").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect(),
                HashMap::new(),
            )),
            _ => None,
        };
        let has_dump = dump_acts.is_some();

        let graph_needs_position_ids = graph
            .ops
            .iter()
            .any(|o| matches!(o, Operator::Aten { .. }));

        // Vulkan: resident-weight MatMuls reading the same input (Q/K/V,
        // gate/up) run as one device submit; the leader op computes them all.
        let vk_followers: HashMap<usize, Vec<usize>> = match self.vulkan.as_ref() {
            Some(vk) => vulkan_matmul_groups(&graph.ops, |w| vk.has_weight(w)),
            None => HashMap::new(),
        };

        // Shared op-range runner used by eager prefill/decode, whole-graph CUDA capture,
        // and piecewise/segmented CUDA capture.
        let mut run_op_range = |ctx: &mut ExecContext,
                                op_range: std::ops::Range<usize>,
                                decode_positions: Option<&Tensor>,
                                paged_step: Option<&flash_paged::PagedStep>,
                                decode_seq_slots: Option<&Tensor>|
         -> Result<()> {
            if graph_needs_position_ids && !ctx.activations_mut().contains_key("position_ids") {
                let pos_t = if let Some(pos) = decode_positions {
                    // Pure on-GPU cast from captured decode positions (zero host sync).
                    pos.unsqueeze(0)?.to_dtype(DType::I64)?
                } else {
                    let mut pos_vec = Vec::with_capacity(total_tokens);
                    for (i, &sid) in batch.seq_ids.iter().enumerate() {
                        let start_pos = kv_cache.get_seq_len(sid) as i64;
                        let len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as i64;
                        for offset in 0..len {
                            pos_vec.push(start_pos + offset);
                        }
                    }
                    Tensor::from_vec(pos_vec, (1, total_tokens), &dev)?
                };
                ctx.insert("position_ids".to_string(), pos_t);
            }
            let mut visual_segs: Vec<crate::backends::multimodal::SeqMedia> = Vec::new();
            let mut audio_segs: Vec<crate::backends::multimodal::SeqMedia> = Vec::new();
            let mut media_spans: Vec<(usize, usize)> = Vec::new();
            let mut cos_sin_step_cache: HashMap<(usize, u32), (Tensor, Tensor)> = HashMap::new();
            let mut vk_pending: HashMap<usize, Tensor> = HashMap::new();

        // Execute operators sequentially over `op_range`
        for idx in op_range {
            let op = &graph.ops[idx];
            let profile_t_op_start = profile_step.then(Instant::now);
            match op {
                Operator::Embed { input_ids, weight, output } => {
                    let ids = ctx.get(input_ids)?;
                    let table = self.get_weight(weight, &mut local_cache)?;
                    let (b_sz, seq_len) = ids.dims2()?;
                    let out = if table.device().is_cpu() {
                        let ids_cpu = ids.to_device(&Device::Cpu)?;
                        let ids_flat = ids_cpu.flatten_all()?;
                        let out_flat = table.index_select(&ids_flat, 0)?;
                        let out_cpu = out_flat.reshape((b_sz, seq_len, table.dim(1)?))?;
                        out_cpu.to_device(&self.device)?
                    } else {
                        let ids_flat = ids.flatten_all()?;
                        let out_flat = table.index_select(&ids_flat, 0)?;
                        out_flat.reshape((b_sz, seq_len, table.dim(1)?))?
                    };
                    // Normalize to compute_dtype at the embedding stage so all downstream
                    // activations flow in a consistent dtype (avoids F32/F16 mix from GGUF dequant)
                    let out = if out.dtype() != self.compute_dtype {
                        out.to_dtype(self.compute_dtype)?
                    } else {
                        out
                    };
                    ctx.insert(output.clone(), out);
                }
                Operator::RMSNorm { input, weight, output, eps } => {
                    let in_t = ctx.get(input)?;
                    // No dtype pre-alignment here: RmsNorm::forward always upcasts both
                    // x and weight to F32 internally for the actual computation, so
                    // pre-casting the weight to in_t's dtype here (e.g. F16 on CUDA) just
                    // to have it immediately upcast back to F32 inside forward() was two
                    // wasted full-vector GPU casts per call, every layer, every token -
                    // confirmed via LLM_PROFILE_STEP=1 showing `norm` disproportionately
                    // dominating CUDA decode time (~37%, more than matmul).
                    // Norm weights prepared once per (weight, activation dtype):
                    // dtype-matched for the fused kernel and with the Gemma-style
                    // `1 + w` already applied, instead of a cast (+ affine) launch
                    // on every call.
                    let key = (weight.clone(), in_t.dtype(), is_gemma_hf);
                    let cached = self.norm_w_cache.lock().get(&key).cloned();
                    let w_t = match cached {
                        Some(w) => w,
                        None => {
                            let w = self.get_weight(weight, &mut local_cache)?.to_device(in_t.device())?;
                            let w = if is_gemma_hf { w.affine(1.0, 1.0)? } else { w };
                            let w = w.to_dtype(in_t.dtype())?;
                            self.norm_w_cache.lock().insert(key, w.clone());
                            w
                        }
                    };
                    // Vulkan keeps norms on the host: a per-op device round
                    // trip (~80 us) costs far more than a row norm on the CPU.
                    let out = RmsNorm::new(w_t, *eps as f64, false).forward(&in_t)?;
                    ctx.insert(output.clone(), out);
                }
                Operator::MatMul { input, weight, bias, output } => {
                    let mut in_t = ctx.get(input)?;
                    // Prefill optimization: `lm_head` only needs the LAST token's hidden
                    // state per sequence (not all `total_tokens` during prefill). Slicing
                    // before the `[S, hidden] @ [hidden, vocab]` projection cuts prefill
                    // lm_head compute and VRAM by up to 750x (e.g. 750-token audio prefill).
                    if (output == "logits" || output == "raw_logits")
                        && in_t.rank() == 3
                        && in_t.dim(1)? > num_seqs
                    {
                        let last_indices: Vec<u32> = (0..num_seqs)
                            .map(|i| batch.cu_seqlens[i + 1].saturating_sub(1))
                            .collect();
                        let idx_t = Tensor::from_vec(last_indices, num_seqs, in_t.device())?;
                        in_t = in_t.index_select(&idx_t, 1)?.contiguous()?;
                    }
                    let qmatmul_opt = compiled_qmatmul.get(idx).and_then(|o| o.as_ref());
                    // Vulkan: weight resident in device memory (uploaded once
                    // at load in its storage format); only activations move.
                    let vk_resident = self.vulkan.as_ref().filter(|vk| vk.has_weight(weight));

                    let out = if let Some(t) = vk_pending.remove(&idx) {
                        t
                    } else if let Some(vk) = vk_resident {
                        let k = *in_t.dims().last().ok_or_else(|| anyhow!("matmul {weight}: scalar input"))?;
                        let m = in_t.elem_count() / k.max(1);
                        let group: Vec<usize> =
                            std::iter::once(idx).chain(vk_followers.get(&idx).into_iter().flatten().copied()).collect();
                        let mut names: Vec<&str> = Vec::with_capacity(group.len());
                        for &j in &group {
                            let Operator::MatMul { weight: wj, .. } = &graph.ops[j] else {
                                return Err(anyhow!("vulkan matmul group: op {j} is not a MatMul"));
                            };
                            let (_, wk) = vk.weight_shape(wj).ok_or_else(|| anyhow!("vulkan weight {wj} vanished"))?;
                            if wk != k {
                                return Err(anyhow!("matmul {wj}: input dim {k} != weight in-features {wk}"));
                            }
                            names.push(wj);
                        }
                        let xs: Vec<f32> = in_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                        let ys = vk.matmul_weights(&names, &xs, m)?;
                        let mut lead = None;
                        for ((&j, name), y) in group.iter().zip(&names).zip(ys) {
                            let (n, _) = vk.weight_shape(name).ok_or_else(|| anyhow!("vulkan weight {name} vanished"))?;
                            let mut dims = in_t.dims().to_vec();
                            if let Some(last) = dims.last_mut() {
                                *last = n;
                            }
                            let t = Tensor::from_vec(y, dims, in_t.device())?;
                            if j == idx {
                                lead = Some(t);
                            } else {
                                vk_pending.insert(j, t);
                            }
                        }
                        lead.ok_or_else(|| anyhow!("vulkan matmul group lost its leader {weight}"))?
                    } else if let Some(qmatmul) = qmatmul_opt {
                        let in_t_f32 = if in_t.dtype() != DType::F32 {
                            in_t.to_dtype(DType::F32)?
                        } else {
                            in_t.clone()
                        };
                        // On CUDA, candle-core's MMQ/MMVQ kernels quantize activations into
                        // Q8_1 blocks whose block sum `s` is stored as `f16` (max 65504).
                        // `q/k/v/o/gate/up/lm_head` receive unit-RMS normalized or attention
                        // inputs that never approach 65504; only `down_proj` (receiving
                        // un-normalized SwiGLU/GeGLU products) can spike past f16 range.
                        // Guarding `down_proj` alone avoids ~860 extra GPU kernels + H2D
                        // uploads per batched decode step while keeping Granite & peers safe.
                        if let Some(one) = one_f32.as_ref().filter(|_| weight.contains("down_proj")) {
                            let max_abs = in_t_f32.abs()?.max_all()?;
                            let scale = (max_abs / 128.0)?.maximum(one)?;
                            let scaled_in = in_t_f32.broadcast_div(&scale)?;
                            crate::backends::moe::qmatmul_forward_any(qmatmul, &scaled_in)?.broadcast_mul(&scale)?
                        } else {
                            // Weight may be host-resident (partial offload).
                            crate::backends::moe::qmatmul_forward_any(qmatmul, &in_t_f32)?
                        }
                    } else {
                        // Align input dtype to F32 for the matmul itself, same invariant as
                        // the qmatmul branch above and for the same reason: f16 overflows at
                        // ~65504, and this project's own models (Qwen 2.5's residual stream
                        // reaches ~43k by layer 0) cross that ceiling within a few layers,
                        // producing NaN that poisons every subsequent layer. This branch
                        // handles every DENSE weight (plain HF safetensors, and AWQ/GPTQ/MLX
                        // dequantized weights, which are stored as plain dense tensors, not
                        // QMatMul) - confirmed missing this fix by reproducing garbage CUDA
                        // output on a real Qwen2-1.5B-Instruct checkpoint (head_dim=128,
                        // 28 layers) that generated correctly once forced to F32 here, and
                        // correctly on the CPU backend (which already used F32 throughout)
                        // the whole time.
                        // Matmul in the weight's own (native) dtype on accelerators.
                        let w_native = self.get_weight(weight, &mut local_cache)?;
                        let mm_dt = if self.device.is_cpu() || !is_float_dtype(w_native.dtype()) {
                            DType::F32
                        } else {
                            w_native.dtype()
                        };
                        // F16 GEMM: pre-scale the input so neither it nor the
                        // product can exceed F16's 65504 (residual streams of real
                        // models reach ~4e4); rescaled after the GEMM.
                        let f16_scale = if mm_dt == DType::F16 {
                            let x32 = in_t.to_dtype(DType::F32)?;
                            Some(((x32.abs()?.max_all()? / 256.0)?.maximum(1.0f64)?).to_dtype(DType::F32)?)
                        } else {
                            None
                        };
                        let in_t_src = match &f16_scale {
                            Some(sc) => in_t.to_dtype(DType::F32)?.broadcast_div(sc)?,
                            None => in_t.clone(),
                        };
                        let in_t_aligned = if in_t_src.dtype() != mm_dt {
                            in_t_src.to_dtype(mm_dt)?
                        } else {
                            in_t_src
                        };

                        // Dense weights on this path are pre-transposed to
                        // [in_features, out_features] and cast to F32 once at load time
                        // (see `load_weights`'s "pre-transpose dense MatMul weights" pass) -
                        // rebuilding this via a full device-side transpose+copy on every
                        // decode step was a real, measured bottleneck (a from-scratch
                        // transpose+contiguous of every dense weight, every layer, every
                        // token). A runtime cache keyed by weight name was tried first and
                        // reverted: it doubled steady-state VRAM (original + transposed copy
                        // both resident) and OOM'd this 8GB card on a 1.5B model - doing it
                        // once at load, replacing the original entry instead of duplicating
                        // it, avoids that entirely.
                        let w_t_final = w_native.to_device(in_t.device())?;
                        let w_t_final = if w_t_final.dtype() != mm_dt {
                            w_t_final.to_dtype(mm_dt)?
                        } else {
                            w_t_final
                        };
                        // Skip the transpose only for weights the load-time pass actually
                        // pre-transposed (tracked explicitly in
                        // `pretransposed_matmul_weights`, NOT inferred from shape - a
                        // shape-based "does this still need transposing?" check was tried
                        // here instead and is WRONG for square weights, e.g.
                        // `q_proj`/`o_proj` where hidden_size == hidden_size: a transposed
                        // square matrix has the same `dim(1)` value as an untransposed one,
                        // so the check can't tell them apart and silently re-transposes
                        // - undoing the load-time fix - confirmed by reproducing exactly
                        // this failure, garbage output only for the square-projection
                        // layers, on real CUDA hardware). Anything not in the set (the rare
                        // tied-embedding-without-separate-lm_head-tensor edge case, skipped
                        // at load time because the same tensor doubles as the embedding
                        // table) falls back to transposing here, same as before this
                        // optimization existed.
                        let w_t_final = if self.pretransposed_matmul_weights.contains(weight) {
                            w_t_final
                        } else {
                            let last_dim = in_t_aligned.dim(in_t_aligned.rank() - 1)?;
                            if w_t_final.rank() == 2 && last_dim == w_t_final.dim(1)? {
                                // Zero-copy strided transposed view: cuBLAS/Metal/CPU GEMM
                                // reads it with a transpose flag — avoids copying a 272 MB+
                                // tied embedding table on every decode step.
                                w_t_final.t()?
                            } else {
                                w_t_final
                            }
                        };

                        let rank_in = in_t_aligned.rank();
                        let res = if rank_in == 3 {
                            let (b, m, k) = in_t_aligned.dims3()?;
                            let in_t_2d = in_t_aligned.reshape((b * m, k))?;
                            let res_2d = in_t_2d.matmul(&w_t_final)?;
                            let n = res_2d.dim(1)?;
                            res_2d.reshape((b, m, n))?
                        } else {
                            in_t_aligned.matmul(&w_t_final)?
                        };
                        match f16_scale {
                            Some(sc) => res.to_dtype(DType::F32)?.broadcast_mul(&sc)?.to_dtype(self.compute_dtype)?,
                            None => res,
                        }
                    };

                    let mut out = out;
                    if let Some(bias_name) = bias {
                        let b_t = self.get_weight(bias_name, &mut local_cache)?.to_device(out.device())?;
                        let b_t_aligned = if b_t.dtype() != out.dtype() {
                            b_t.to_dtype(out.dtype())?
                        } else {
                            b_t
                        };
                        out = out.broadcast_add(&b_t_aligned)?;
                    }

                    ctx.insert(output.clone(), out);
                }
                Operator::Rope { q, k, output_q, output_k, layer_idx, rope_theta } => {
                    let q_t = ctx.get(q)?;
                    let k_t = ctx.get(k)?;
                    let (b_sz, seq_len, q_dim) = q_t.dims3()?;
                    let (_, _, k_dim) = k_t.dims3()?;

                    let head_dim = meta.get_head_dim(*layer_idx);
                    let layer_n_heads = q_dim / head_dim;
                    let layer_n_kv_heads = k_dim / head_dim;
                    let layer_head_dim = head_dim;
                    let layer_k_head_dim = head_dim;

                    let q_4d = q_t.reshape((b_sz, seq_len, layer_n_heads, layer_head_dim))?;
                    let k_4d = k_t.reshape((b_sz, seq_len, layer_n_kv_heads, layer_k_head_dim))?;

                    let eff_rope_dim = self.rope_dim.filter(|&d| d > 0 && d < head_dim).unwrap_or(head_dim);
                    let key = (eff_rope_dim, rope_theta.to_bits());
                    let (cos, sin) = match cos_sin_step_cache.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let inv_freq = self.get_inv_freq(eff_rope_dim, *rope_theta, q_4d.device())?;
                            let half_dim = eff_rope_dim / 2;
                            let (c, s) = match decode_positions {
                                Some(pos_gpu) => crate::backends::attention::build_cos_sin_from_positions(b_sz, seq_len, pos_gpu, &inv_freq, q_4d.dtype())?,
                                None => crate::backends::attention::build_cos_sin(b_sz, seq_len, batch, &kv_cache, &inv_freq, q_4d.dtype(), q_4d.device())?,
                            };
                            let c = c.reshape((b_sz, seq_len, 1, half_dim))?;
                            let s = s.reshape((b_sz, seq_len, 1, half_dim))?;
                            e.insert((c.clone(), s.clone()));
                            (c, s)
                        }
                    };

                    let (q_out_4d, k_out_4d) = crate::backends::attention::apply_rope_with_cos_sin_mode(&q_4d, &k_4d, &cos, &sin, *rope_theta, self.use_neox_rope)?;
                    let q_out = q_out_4d.reshape((b_sz, seq_len, layer_n_heads * layer_head_dim))?;
                    let k_out = k_out_4d.reshape((b_sz, seq_len, layer_n_kv_heads * layer_k_head_dim))?;
                    ctx.insert(output_q.clone(), q_out);
                    ctx.insert(output_k.clone(), k_out);
                }
                Operator::RopeQ { q, output_q, layer_idx, rope_theta } => {
                    let q_t = ctx.get(q)?;
                    let (b_sz, seq_len, q_dim) = q_t.dims3()?;

                    let head_dim = meta.get_head_dim(*layer_idx);
                    let layer_n_heads = q_dim / head_dim;
                    let layer_head_dim = head_dim;

                    let q_4d = q_t.reshape((b_sz, seq_len, layer_n_heads, layer_head_dim))?;

                    let eff_rope_dim = self.rope_dim.filter(|&d| d > 0 && d < head_dim).unwrap_or(head_dim);
                    let key = (eff_rope_dim, rope_theta.to_bits());
                    let (cos, sin) = match cos_sin_step_cache.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let inv_freq = self.get_inv_freq(eff_rope_dim, *rope_theta, q_4d.device())?;
                            let half_dim = eff_rope_dim / 2;
                            let (c, s) = match decode_positions {
                                Some(pos_gpu) => crate::backends::attention::build_cos_sin_from_positions(b_sz, seq_len, pos_gpu, &inv_freq, q_4d.dtype())?,
                                None => crate::backends::attention::build_cos_sin(b_sz, seq_len, batch, &kv_cache, &inv_freq, q_4d.dtype(), q_4d.device())?,
                            };
                            let c = c.reshape((b_sz, seq_len, 1, half_dim))?;
                            let s = s.reshape((b_sz, seq_len, 1, half_dim))?;
                            e.insert((c.clone(), s.clone()));
                            (c, s)
                        }
                    };

                    let q_out_4d = crate::backends::attention::apply_rope_q_with_cos_sin_mode(&q_4d, &cos, &sin, *rope_theta, self.use_neox_rope)?;
                    let q_out = q_out_4d.reshape((b_sz, seq_len, layer_n_heads * layer_head_dim))?;
                    ctx.insert(output_q.clone(), q_out);
                }
                Operator::RopeSkip { q, k, output_q, output_k } => {
                    let q_t = ctx.get(q)?;
                    let k_t = ctx.get(k)?;
                    ctx.insert(output_q.clone(), q_t.clone());
                    ctx.insert(output_k.clone(), k_t.clone());
                }
                Operator::PagedAttention { q, k, v, output, layer_idx, n_heads: _, n_kv_heads: _, head_dim: _ } => {
                    let q_t = ctx.get(q)?;

                    let (b_sz, seq_len, q_dim) = q_t.dims3()?;
                    
                    let head_dim = meta.get_head_dim(*layer_idx);
                    let layer_n_heads = q_dim / head_dim;
                    let layer_head_dim = head_dim;
                    
                    let q_4d = q_t.reshape((b_sz, seq_len, layer_n_heads, layer_head_dim))?;

                    let is_shared = meta.is_kv_shared(*layer_idx);
                    let q_dev = q_4d.device();

                    {
                        let mut seq_blocks_map = self.seq_blocks.lock();
                        for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
                            seq_blocks_map.insert(seq_id, batch.block_tables[i].clone());
                        }
                    }

                    let is_quantized = self.kv_config.dtype == KvDtype::Q8 || self.kv_config.dtype == KvDtype::Q4;
                    let r_tensor = if is_quantized {
                        Some(self.get_hadamard(head_dim, q_4d.dtype(), q_dev)?)
                    } else {
                        None
                    };

                    let q_4d_rotated = if let Some(ref r) = r_tensor {
                        q_4d.reshape(((), head_dim))?.matmul(r)?.reshape(q_4d.dims())?
                    } else {
                        q_4d.clone()
                    };

                    let (k_4d, v_4d, n_kv_heads) = if !is_shared {
                        let k_t = ctx.get(k)?;
                        let v_t = ctx.get(v)?;
                        let (_, _, k_dim) = k_t.dims3()?;
                        let n_kv_heads = k_dim / head_dim;
                        let k_4d = k_t.reshape((b_sz, seq_len, n_kv_heads, layer_head_dim))?;
                        let mut v_4d = v_t.reshape((b_sz, seq_len, n_kv_heads, layer_head_dim))?;
                        if meta.ple_dim.is_some() {
                            v_4d = rms_norm_no_scale(&v_4d, meta.rms_norm_eps as f64)?;
                        }
                        
                        let k_4d_rotated = if let Some(ref r) = r_tensor {
                            k_4d.reshape(((), head_dim))?.matmul(r)?.reshape(k_4d.dims())?
                        } else {
                            k_4d
                        };
                        (Some(k_4d_rotated), Some(v_4d), n_kv_heads)
                    } else {
                        (None, None, meta.n_kv_heads)
                    };

                    let mut gpu_cache = self.gpu_kv_cache.lock();
                    let block_size = self.kv_config.block_size;

                    // Loop-invariant (same for every sequence this layer processes this
                    // step) - hoisted out of the per-sequence loop below, where they used
                    // to be recomputed on every iteration for no reason.
                    let src_layer = if is_shared {
                        meta.get_kv_source_layer(*layer_idx)
                    } else {
                        *layer_idx
                    };
                    let n_rep = layer_n_heads / n_kv_heads;
                    let window_len = meta.get_sliding_window_len(*layer_idx);
                    let softmax_scale = if let Some(s) = meta.attention_scale {
                        s
                    } else if meta.ple_dim.is_some() {
                        1.0
                    } else {
                        (1.0 / (layer_head_dim as f64).sqrt()) as f32
                    };

                    let att_out_flat = if let Some(ps) = paged_step {
                        let pool = {
                            let mut pools = self.paged_kv_pools.lock();
                            let need = ps.max_block + 1;
                            let cur = pools.get(&src_layer).map(|p| p.blocks()).transpose()?.unwrap_or(0);
                            if cur < need {
                                // Grow by doubling; existing pages are copied once.
                                let cap = need.next_power_of_two().max(256);
                                let q8 = self.kv_config.dtype == KvDtype::Q8;
                                let grown = flash_paged::PagedPool::zeros(cap, n_kv_heads, layer_head_dim, self.compute_dtype, q8, q_dev)?;
                                if let Some(old) = pools.get(&src_layer) {
                                    grown.copy_from(old)?;
                                }
                                pools.insert(src_layer, grown);
                                self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            }
                            pools.get(&src_layer).cloned().ok_or_else(|| anyhow!("paged KV pool for layer {src_layer} missing"))?
                        };
                        if let (Some(k4), Some(v4)) = (k_4d.as_ref(), v_4d.as_ref()) {
                            let d = n_kv_heads * layer_head_dim;
                            pool.write(&ps.slots, &k4.reshape((seq_len, d))?, &v4.reshape((seq_len, d))?)?;
                        }
                        let q3 = q_4d_rotated.squeeze(0)?;
                        let out = pool.attention(&q3, ps, softmax_scale, window_len)?;
                        out.reshape((seq_len, layer_n_heads * layer_head_dim))?
                    } else {
                    for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
                        let block_table = &batch.block_tables[i];
                        let offset = kv_cache.get_seq_len(seq_id);
                        // `q_4d`/`k_4d`/`v_4d` are packed as `(1, total_tokens, ...)` (see the
                        // `input_ids` construction earlier in `forward_pass`), so this
                        // sequence's slice of the token axis is `cu_seqlens[i]..cu_seqlens[i+1]`
                        // — NOT `narrow(0, i, 1)`, which would assume (incorrectly, whenever
                        // sequences in this batch have different lengths) that dim 0 is a
                        // per-sequence batch axis of matching uniform length.
                        let tok_start = batch.cu_seqlens[i] as usize;
                        let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;

                        if !is_shared {
                            // `k_4d`/`v_4d` are `Some(..)` exactly when `!is_shared` (see the
                            // construction above), so both are guaranteed populated here.
                            let k_4d_val = k_4d.as_ref().unwrap();
                            let v_4d_val = v_4d.as_ref().unwrap();
                            let k_i = k_4d_val.narrow(1, tok_start, this_seq_len)?;
                            let v_i = v_4d_val.narrow(1, tok_start, this_seq_len)?;

                            let mut t_start = 0;
                            while t_start < this_seq_len {
                                let abs_idx = offset + t_start;
                                let block_idx = abs_idx / block_size;
                                let start_block_offset = abs_idx % block_size;
                                let block_id = *block_table.get(block_idx).ok_or_else(|| anyhow!(
                                    "block_idx {} out of range for this sequence's block_table \
                                     (len={}) — scheduler/backend KV-allocation mismatch",
                                    block_idx, block_table.len()
                                ))?;

                                let chunk_len = std::cmp::min(this_seq_len - t_start, block_size - start_block_offset);
                                let t_end = t_start + chunk_len;
                                
                                let k_chunk = k_i.narrow(1, t_start, chunk_len)?;
                                let v_chunk = v_i.narrow(1, t_start, chunk_len)?;
                                
                                // `HashMap::entry(..).or_insert_with(..)` requires an infallible
                                // closure, but `Tensor::zeros` can fail (e.g. allocation
                                // failure), so we build the entry fallibly outside of
                                // `or_insert_with` and propagate any error via `?` instead of
                                // unwrapping inside the closure.
                                if !gpu_cache.contains_key(&(*layer_idx, block_id)) {
                                    let dev = q_dev;
                                    let dtype = self.kv_config.dtype;
                                    let comp_dtype = self.compute_dtype;

                                    let (k_block, k_scale) = if dtype == KvDtype::Q8 || dtype == KvDtype::Q4 {
                                        let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), DType::U8, dev)?;
                                        let s = Tensor::zeros((1, block_size, n_kv_heads, 1), comp_dtype, dev)?;
                                        (d, Some(s))
                                    } else {
                                        let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), comp_dtype, dev)?;
                                        (d, None)
                                    };

                                    let (v_block, v_scale) = if dtype == KvDtype::Q8 || dtype == KvDtype::Q4 {
                                        let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), DType::U8, dev)?;
                                        let s = Tensor::zeros((1, block_size, n_kv_heads, 1), comp_dtype, dev)?;
                                        (d, Some(s))
                                    } else {
                                        let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), comp_dtype, dev)?;
                                        (d, None)
                                    };

                                    gpu_cache.insert(
                                        (*layer_idx, block_id),
                                        BlockData { k: k_block, k_scale, v: v_block, v_scale },
                                    );
                                }
                                let block_data = gpu_cache
                                    .get_mut(&(*layer_idx, block_id))
                                    .ok_or_else(|| anyhow!("Block ID {} for layer {} was just inserted but is missing", block_id, layer_idx))?;
                                
                                if self.kv_config.dtype == KvDtype::Q8 || self.kv_config.dtype == KvDtype::Q4 {
                                    // Cast to compute_dtype before quantizing (dequantize() returns F32)
                                    let k_chunk_cast = k_chunk.to_dtype(self.compute_dtype)?;
                                    let v_chunk_cast = v_chunk.to_dtype(self.compute_dtype)?;
                                    let (q_k, q_k_scale) = quantize(&k_chunk_cast, self.kv_config.dtype, self.compute_dtype)?;
                                    let (q_v, q_v_scale) = quantize(&v_chunk_cast, self.kv_config.dtype, self.compute_dtype)?;
                                    
                                    // `k_scale`/`v_scale` are always `Some` for Q8/Q4 blocks:
                                    // they are created `Some` above whenever `dtype` is Q8/Q4
                                    // (this same branch condition), and never reset to `None`.
                                    block_data.k = update_block_tensor(&block_data.k, &q_k, start_block_offset, chunk_len)?;
                                    block_data.k_scale = Some(update_block_tensor(block_data.k_scale.as_ref().unwrap(), &q_k_scale, start_block_offset, chunk_len)?);

                                    block_data.v = update_block_tensor(&block_data.v, &q_v, start_block_offset, chunk_len)?;
                                    block_data.v_scale = Some(update_block_tensor(block_data.v_scale.as_ref().unwrap(), &q_v_scale, start_block_offset, chunk_len)?);
                                } else {
                                    // Ensure dtype matches the initialized block (F16 on Metal/CUDA, F32 on CPU)
                                    let k_chunk_cast = if k_chunk.dtype() != self.compute_dtype {
                                        k_chunk.to_dtype(self.compute_dtype)?
                                    } else {
                                        k_chunk
                                    };
                                    let v_chunk_cast = if v_chunk.dtype() != self.compute_dtype {
                                        v_chunk.to_dtype(self.compute_dtype)?
                                    } else {
                                        v_chunk
                                    };
                                    block_data.k = update_block_tensor(&block_data.k, &k_chunk_cast, start_block_offset, chunk_len)?;
                                    block_data.v = update_block_tensor(&block_data.v, &v_chunk_cast, start_block_offset, chunk_len)?;
                                }
                                
                                t_start = t_end;
                            }
                        }
                    }

                    // Per-sequence KV history fetch - ALWAYS runs (both the fused flash
                    // path and the old per-sequence loop below consume this), so this is
                    // now the one, shared place this lookup/extend happens instead of being
                    // duplicated per path.
                    let mut per_seq_hist: Vec<(Tensor, Tensor, usize)> = Vec::with_capacity(batch.seq_ids.len());
                    for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
                        let block_table = &batch.block_tables[i];
                        let offset = kv_cache.get_seq_len(seq_id);
                        let tok_start = batch.cu_seqlens[i] as usize;
                        let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;
                        let total_len = offset + this_seq_len;

                        // Fast path: extend the cached, already-repeated/transposed/contiguous
                        // K/V history instead of rebuilding it from block storage every step
                        // (see `rebuild_kv_history_from_blocks`'s doc comment for why this is
                        // the dominant real cost of long-context decode). Covers the quantized
                        // (Q8/Q4, Hadamard-rotated) KV path too: `k_4d`/`v_4d` here already ARE
                        // the rotated tensors (the rotation is applied once, upstream, before
                        // this match arm - see `k_4d_rotated` above), and the new chunk is put
                        // through the exact same quantize-then-dequantize round trip the block
                        // store itself applies, so this stays bit-identical to reading the same
                        // chunk back from `gpu_cache` rather than trading precision for speed.
                        let cached_entry = self.kv_history_cache.lock().get(&(seq_id, src_layer)).cloned();

                        let (k_hist_rep, v_hist_rep, total_seq_len) = match cached_entry {
                            Some((cached_len, cached_k, cached_v)) if cached_len == total_len => {
                                // A KV-shared layer whose owning layer already extended the
                                // cache to this exact length earlier in this same
                                // forward_pass call - nothing left to do.
                                (cached_k, cached_v, cached_len)
                            }
                            Some((cached_len, cached_k, cached_v)) if cached_len == offset && !is_shared => {
                                // Common decode-step case: append just the newly computed
                                // tokens onto the cached history instead of re-reading,
                                // re-dequantizing, and re-repeating the entire past.
                                let k_4d_val = k_4d.as_ref().unwrap();
                                let v_4d_val = v_4d.as_ref().unwrap();
                                let k_i = k_4d_val.narrow(1, tok_start, this_seq_len)?;
                                let v_i = v_4d_val.narrow(1, tok_start, this_seq_len)?;
                                let (k_i, v_i) = if is_quantized {
                                    let k_cast = k_i.to_dtype(self.compute_dtype)?;
                                    let v_cast = v_i.to_dtype(self.compute_dtype)?;
                                    let (q_k, q_k_scale) = quantize(&k_cast, self.kv_config.dtype, self.compute_dtype)?;
                                    let (q_v, q_v_scale) = quantize(&v_cast, self.kv_config.dtype, self.compute_dtype)?;
                                    (
                                        dequantize(&q_k, &q_k_scale, self.kv_config.dtype, self.compute_dtype)?,
                                        dequantize(&q_v, &q_v_scale, self.kv_config.dtype, self.compute_dtype)?,
                                    )
                                } else {
                                    (k_i, v_i)
                                };
                                // Kept un-repeated (n_kv_heads-wide, not n_heads-wide) - see
                                // this cache's own doc note below for why. Still needs the
                                // dtype-align-to-cache step: `k_4d`/`v_4d` (this layer's own
                                // K/V projection output `k_i`/`v_i` comes from) can be F32 on
                                // some architectures/code paths (confirmed real on Gemma-4)
                                // even when the cache itself is reliably `compute_dtype`
                                // (F16) - `repeat_kv` used to be the thing this cast ran
                                // after, but removing it doesn't remove the need for the cast
                                // itself.
                                let k_new = k_i.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                                let v_new = v_i.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                                let k_new = if k_new.dtype() != cached_k.dtype() {
                                    k_new.to_dtype(cached_k.dtype())?
                                } else {
                                    k_new
                                };
                                let v_new = if v_new.dtype() != cached_v.dtype() {
                                    v_new.to_dtype(cached_v.dtype())?
                                } else {
                                    v_new
                                };
                                let k_full = Tensor::cat(&[&cached_k, &k_new], 1)?.contiguous()?;
                                let v_full = Tensor::cat(&[&cached_v, &v_new], 1)?.contiguous()?;
                                (k_full, v_full, total_len)
                            }
                            _ => {
                                // Cache miss, or stale/mismatched length (new sequence,
                                // evicted/reused seq_id, prefix-cache reuse, etc.) - safe
                                // fallback to full reconstruction rather than risk building
                                // on top of the wrong history. `n_rep=1`: see this cache's
                                // own doc note on why it stays un-repeated now.
                                let (k, v) = rebuild_kv_history_from_blocks(
                                    &gpu_cache, src_layer, block_table, offset, this_seq_len,
                                    block_size, self.kv_config.dtype, self.compute_dtype, 1,
                                )?;
                                (k, v, total_len)
                            }
                        };

                        // Cached UN-repeated (`n_kv_heads`-wide, not `n_heads`-wide): GQA
                        // expansion is now applied at the point of use instead - the flash
                        // path doesn't need it at all (the kernel broadcasts `n_kv_heads`
                        // over `n_heads` internally), and the old per-sequence loop below
                        // applies `repeat_kv` itself, after windowing (smaller tensor at that
                        // point). For an extreme-MQA model (`n_kv_heads=1`, confirmed real on
                        // Gemma-4-2B: `n_rep=8`), storing the expanded form here was wasting
                        // ~8x the VRAM this cache actually needs - a real, confirmed
                        // contributor to this backend's VRAM ceiling under concurrency.
                        self.kv_history_cache.lock().insert(
                            (seq_id, src_layer),
                            (total_seq_len, k_hist_rep.clone(), v_hist_rep.clone()),
                        );
                        per_seq_hist.push((k_hist_rep, v_hist_rep, total_seq_len));
                    }

                    // Fused, batched attention (see `flash_paged`'s module doc) - one kernel
                    // call for the WHOLE batch instead of the per-sequence loop below, using
                    // the SAME cached per-sequence histories just computed above (so this has
                    // the same memory/compute footprint as the existing per-sequence loop per
                    // step, not an extra from-scratch gather of every physical block every
                    // step - an earlier version of this code did that and regressed badly at
                    // higher concurrency). `is_eligible` is a deterministic function of KV
                    // dtype/device, decided once per layer - never a silent "try, then fall
                    // back on failure" path. `None` means "not applicable here", not an
                    // error; an `Err` once eligible propagates as a real failure.
                    let flash_args = flash_paged::FlashPagedArgs {
                        q: &q_4d_rotated,
                        head_dim: layer_head_dim,
                        cu_seqlens: &batch.cu_seqlens,
                        per_seq_hist: &per_seq_hist,
                        softmax_scale,
                        window_len,
                    };
                    let flash_result = flash_paged::try_run(self.kv_config.dtype, q_dev, &flash_args)?;

                    let att_out_flat = if let Some(flash_out) = flash_result {
                        // (total_q_tokens, n_heads, head_dim) -> (total_q_tokens, n_heads*head_dim)
                        flash_out.reshape((seq_len, layer_n_heads * layer_head_dim))?
                    } else {
                    let mut att_outputs = Vec::with_capacity(batch.seq_ids.len());
                    for (i, (k_hist_rep, v_hist_rep, total_seq_len)) in per_seq_hist.iter().cloned().enumerate() {
                        let tok_start = batch.cu_seqlens[i] as usize;
                        let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;

                        // Sliding window is applied to a local view only - the cache above
                        // always holds the full un-windowed history so later steps can keep
                        // extending it correctly.
                        //
                        // Narrowing to one global `window_len` slice is only exact when
                        // this step contributes exactly ONE new token (`this_seq_len == 1`,
                        // true for every decode step): then there is only one query
                        // position, so one shared window start is unambiguous. For a
                        // multi-token chunk (`this_seq_len > 1`) on a CONTINUATION prefill
                        // (`offset > 0`, so `total_seq_len > w` is possible even with
                        // `this_seq_len <= w`), narrowing to the window ending at the
                        // CHUNK's last token would cut off valid history for the chunk's
                        // EARLIER tokens, each of which has its own, smaller, valid window
                        // start - a real bug (confirmed by tracing a concrete case: offset=8,
                        // this_seq_len=5, window=10 narrows to history positions [3..13), but
                        // the chunk's first query at absolute position 8 needs positions
                        // [0..8], missing 0..3 entirely). Also covers the earlier-confirmed
                        // underflow case (`this_seq_len > window_len`, e.g. a single
                        // first-ever prefill longer than the window). Keep the full,
                        // un-narrowed history in both cases and let the mask enforce both
                        // the causal AND window bounds per-query instead.
                        let (k_hist_rep, v_hist_rep, total_seq_len, mask_window) = match window_len {
                            Some(w) if total_seq_len > w && this_seq_len == 1 => {
                                let start_idx = total_seq_len - w;
                                (k_hist_rep.narrow(1, start_idx, w)?, v_hist_rep.narrow(1, start_idx, w)?, w, None)
                            }
                            Some(w) if total_seq_len > w => (k_hist_rep, v_hist_rep, total_seq_len, Some(w)),
                            _ => (k_hist_rep, v_hist_rep, total_seq_len, None),
                        };

                        // `per_seq_hist` now stores UN-repeated (`n_kv_heads`-wide) history
                        // (see where it's populated above) - expand to `n_heads`-wide here,
                        // after windowing (smaller tensor at this point than before it).
                        let k_hist_rep = repeat_kv(k_hist_rep, n_rep)?.contiguous()?;
                        let v_hist_rep = repeat_kv(v_hist_rep, n_rep)?.contiguous()?;

                        let q_i = q_4d_rotated.narrow(1, tok_start, this_seq_len)?.squeeze(0)?;
                        let q_i = q_i.transpose(0, 1)?.contiguous()?; // (n_heads, this_seq_len, head_dim)

                        // Align K dtype to Q for scores matmul
                        let k_hist_rep = if k_hist_rep.dtype() != q_i.dtype() {
                            k_hist_rep.to_dtype(q_i.dtype())?
                        } else {
                            k_hist_rep
                        };

                        let scores = q_i.matmul(&k_hist_rep.transpose(1, 2)?.contiguous()?)?;
                        // Kept as the original f64 division (not the hoisted f32
                        // `softmax_scale`, which exists only because the flash kernel
                        // requires an f32 scale) to avoid an extra precision-narrowing
                        // step in this path.
                        let scores_scaled = if let Some(s) = meta.attention_scale {
                            (scores * (s as f64))?
                        } else if meta.ple_dim.is_some() {
                            scores
                        } else {
                            (scores / (layer_head_dim as f64).sqrt())?
                        };

                        let num_tokens = this_seq_len;
                        // Never underflows: in the narrowed branch above, `w >= this_seq_len`
                        // (`total_seq_len` here is that same `w`) is a match guard; in the
                        // un-narrowed branch, `total_seq_len = offset + this_seq_len`, so
                        // `total_seq_len - num_tokens = offset >= 0`.
                        let seq_len_before = total_seq_len - num_tokens;

                        let scores = if num_tokens > 1 || mask_window.is_some() {
                            let mask = self.get_causal_mask(num_tokens, total_seq_len, seq_len_before, mask_window, scores_scaled.dtype(), q_dev)?;
                            scores_scaled.broadcast_add(&mask)?
                        } else {
                            scores_scaled
                        };

                        let probs = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;
                        // Align V dtype to probs (softmax may upcast to F32 on Metal even with F16 input)
                        let v_hist_rep = if v_hist_rep.dtype() != probs.dtype() {
                            v_hist_rep.to_dtype(probs.dtype())?
                        } else {
                            v_hist_rep
                        };
                        let out_i = probs.matmul(&v_hist_rep)?;
                        let out_i = out_i.transpose(0, 1)?.contiguous()?; // (this_seq_len, n_heads, head_dim)
                        let out_i = out_i.reshape((this_seq_len, layer_n_heads * layer_head_dim))?;
                        att_outputs.push(out_i);
                    }

                        // Concatenate along the TOKEN axis (not stack along a batch axis):
                        // each `out_i` has its own `this_seq_len`, which need not match across
                        // sequences in this batch, so `Tensor::stack` (which requires identical
                        // shapes) would panic on a mixed-length batch. Concatenating back-to-back
                        // in `cu_seqlens` order reconstructs the same packed `(1, total_tokens, ..)`
                        // layout as every other tensor flowing through this graph.
                        Tensor::cat(&att_outputs, 0)?
                    };

                    att_out_flat
                    };
                    let total_tokens_out = att_out_flat.dim(0)?;
                    let mut att_out = att_out_flat.reshape((1, total_tokens_out, layer_n_heads * layer_head_dim))?;
                    if let Ok(q_gate) = ctx.get(&format!("layer_{}_q_gate", layer_idx)) {
                        let gate_sig = candle_nn::ops::sigmoid(&q_gate)?;
                        let gate_sig = if gate_sig.dtype() != att_out.dtype() {
                            gate_sig.to_dtype(att_out.dtype())?
                        } else {
                            gate_sig
                        };
                        att_out = att_out.broadcast_mul(&gate_sig)?;
                    }
                    ctx.insert(output.clone(), att_out);
                }
                Operator::Activation { input, output, act } => {
                    let in_t = ctx.get(input)?;
                    let out = match act {
                        HiddenAct::SiLU => candle_nn::ops::silu(&in_t)?,
                        HiddenAct::GeLU => in_t.gelu()?,
                        HiddenAct::ReLU2 => in_t.relu()?.sqr()?,
                    };
                    ctx.insert(output.clone(), out);
                }
                Operator::Mul { lhs, rhs, output } => {
                    let lhs_t = ctx.get(lhs)?;
                    let rhs_t = ctx.get(rhs)?;
                    // Promote to F32 when either side is F32 so F16 never overflows.
                    let (lhs_t, rhs_t) = if lhs_t.dtype() != rhs_t.dtype() {
                        if lhs_t.dtype() == DType::F32 || rhs_t.dtype() == DType::F32 {
                            (
                                if lhs_t.dtype() == DType::F32 { lhs_t } else { lhs_t.to_dtype(DType::F32)? },
                                if rhs_t.dtype() == DType::F32 { rhs_t } else { rhs_t.to_dtype(DType::F32)? },
                            )
                        } else {
                            let d = lhs_t.dtype();
                            (lhs_t, rhs_t.to_dtype(d)?)
                        }
                    } else {
                        (lhs_t, rhs_t)
                    };
                    ctx.insert(output.clone(), lhs_t.broadcast_mul(&rhs_t)?);
                }
                Operator::Add { lhs, rhs, output } => {
                    let lhs_t = ctx.get(lhs)?;
                    let rhs_t = ctx.get(rhs)?;
                    // Always promote residual stream additions to F32 when either side
                    // is F32 — downcasting F32 MatMul outputs to F16 caused F16 overflow
                    // (NaN logits) on deep/scaled models like Granite (embedding_scale=12).
                    let (lhs_t, rhs_t) = if lhs_t.dtype() != rhs_t.dtype() {
                        if lhs_t.dtype() == DType::F32 || rhs_t.dtype() == DType::F32 {
                            (
                                if lhs_t.dtype() == DType::F32 { lhs_t } else { lhs_t.to_dtype(DType::F32)? },
                                if rhs_t.dtype() == DType::F32 { rhs_t } else { rhs_t.to_dtype(DType::F32)? },
                            )
                        } else {
                            let d = lhs_t.dtype();
                            (lhs_t, rhs_t.to_dtype(d)?)
                        }
                    } else {
                        (lhs_t, rhs_t)
                    };
                    ctx.insert(output.clone(), lhs_t.broadcast_add(&rhs_t)?);
                }
                Operator::GatedActivation { gate, up, act, output } => {
                    let g = ctx.get(gate)?;
                    let u = ctx.get(up)?;
                    let a = match act {
                        HiddenAct::SiLU => llm_kernel::fused_elementwise::GateAct::Silu,
                        HiddenAct::GeLU => llm_kernel::fused_elementwise::GateAct::GeluTanh,
                        HiddenAct::ReLU2 => llm_kernel::fused_elementwise::GateAct::Relu2,
                    };
                    ctx.insert(output.clone(), llm_kernel::fused_elementwise::gated_act(&g, &u, a)?);
                }
                Operator::AddRmsNorm { lhs, rhs, weight, eps, sum_output, output } => {
                    let x = ctx.get(lhs)?;
                    let y = ctx.get(rhs)?;
                    // Same promotion as the Add arm: F32 if either side is F32.
                    let sum_dt = if x.dtype() == DType::F32 || y.dtype() == DType::F32 { DType::F32 } else { x.dtype() };
                    // Same prepared weight as the RMSNorm arm (dtype-matched,
                    // Gemma-style `1 + w` already applied).
                    let key = (weight.clone(), sum_dt, is_gemma_hf);
                    let cached = self.norm_w_cache.lock().get(&key).cloned();
                    let w_t = match cached {
                        Some(w) => w,
                        None => {
                            let w = self.get_weight(weight, &mut local_cache)?.to_device(x.device())?;
                            let w = if is_gemma_hf { w.affine(1.0, 1.0)? } else { w };
                            let w = w.to_dtype(sum_dt)?;
                            self.norm_w_cache.lock().insert(key, w.clone());
                            w
                        }
                    };
                    let last = *x.dims().last().ok_or_else(|| anyhow!("AddRmsNorm: scalar input"))?;
                    let (sum, normed) = if w_t.elem_count() == last {
                        llm_kernel::fused_elementwise::add_rms_norm(&x, &y, &w_t, *eps)?
                    } else {
                        // Per-head (QK-norm style) weights: the existing norm path.
                        let x = if x.dtype() == sum_dt { x } else { x.to_dtype(sum_dt)? };
                        let y = if y.dtype() == sum_dt { y } else { y.to_dtype(sum_dt)? };
                        let sum = x.broadcast_add(&y)?;
                        let normed = RmsNorm::new(w_t, *eps as f64, false).forward(&sum)?;
                        (sum, normed)
                    };
                    ctx.insert(sum_output.clone(), sum);
                    ctx.insert(output.clone(), normed);
                }
                Operator::VisualEmbed { pixel_values: _, output } => {
                    let hidden = meta.hidden_dim;
                    if visual_segs.is_empty() && !image_seqs.is_empty() {
                        let enc = self.vision_encoder_on_device()?;
                        for (si, sources) in &image_seqs {
                            let mut encoded = Vec::with_capacity(sources.len());
                            for src in sources.iter() {
                                let px = crate::backends::vision::load_image_with_norm(
                                    src, enc.image_size, enc.image_mean, enc.image_std, &dev,
                                )
                                .with_context(|| format!("sequence {}: failed to load image {}", batch.seq_ids[*si], src.describe()))?
                                .to_dtype(self.compute_dtype)?;
                                encoded.push(enc.encode(&px)?);
                            }
                            visual_segs.push((*si, encoded));
                        }
                    }
                    let out = match visual_segs.first().and_then(|(_, v)| v.first()) {
                        Some(t) => t.clone(),
                        None => Tensor::zeros((1, 1, hidden), self.compute_dtype, &self.device)?,
                    };
                    ctx.insert(output.clone(), out);
                }
                Operator::SpliceTensors { text_embeds, visual_embeds: _, output } => {
                    let t_emb = ctx.get(text_embeds)?;
                    // See `media_pre_divide` above for when embed_scale is cancelled.
                    let (out, spans) = crate::backends::multimodal::splice_media(
                        &t_emb, &batch.token_ids, &batch.cu_seqlens, &visual_segs, "image", media_pre_divide,
                    )?;
                    media_spans.extend(spans);
                    ctx.insert(output.clone(), out);
                }
                Operator::AudioEmbed { audio_values: _, output } => {
                    let hidden = meta.hidden_dim;
                    if audio_segs.is_empty() && !audio_seqs.is_empty() {
                        let enc = self.audio_encoder_on_device()?;
                        for (si, sources) in &audio_seqs {
                            let mut encoded = Vec::with_capacity(sources.len());
                            for src in sources.iter() {
                                let (mel, valid_frames) = crate::backends::audio::load_audio(src, &dev, enc.architecture)
                                    .with_context(|| format!("sequence {}: failed to load audio {}", batch.seq_ids[*si], src.describe()))?;
                                encoded.push(enc.encode(&mel.to_dtype(self.compute_dtype)?, valid_frames)?);
                            }
                            audio_segs.push((*si, encoded));
                        }
                    }
                    let out = match audio_segs.first().and_then(|(_, v)| v.first()) {
                        Some(t) => t.clone(),
                        None => Tensor::zeros((1, 1, hidden), self.compute_dtype, &self.device)?,
                    };
                    ctx.insert(output.clone(), out);
                }
                Operator::SpliceAudioTensors { text_embeds, audio_embeds: _, output } => {
                    let t_emb = ctx.get(text_embeds)?;
                    let (out, spans) = crate::backends::multimodal::splice_media(
                        &t_emb, &batch.token_ids, &batch.cu_seqlens, &audio_segs, "audio", media_pre_divide,
                    )?;
                    media_spans.extend(spans);
                    ctx.insert(output.clone(), out);
                }
                Operator::DeepStackFuse { input, layer_idx, output } => {
                    let in_t = ctx.get(input)?;
                    let hidden_dim = meta.hidden_dim;
                    // Position of this layer among the DeepStack layers.
                    let ds_idx = meta.is_deepstack_layers.as_ref().and_then(|flags| {
                        if !flags.get(*layer_idx).copied().unwrap_or(false) {
                            return None;
                        }
                        Some(flags[..*layer_idx].iter().filter(|&&f| f).count())
                    });
                    let out = match ds_idx {
                        Some(idx) if !visual_segs.is_empty() => {
                            // DeepStack features are concatenated after the main
                            // embedding on the channel axis: slice feature `idx`.
                            let feats: Vec<crate::backends::multimodal::SeqMedia> = visual_segs
                                .iter()
                                .map(|(si, es)| {
                                    let v = es
                                        .iter()
                                        .map(|e| e.narrow(2, (1 + idx) * hidden_dim, hidden_dim))
                                        .collect::<candle_core::Result<Vec<_>>>()?;
                                    Ok((*si, v))
                                })
                                .collect::<Result<_>>()?;
                            crate::backends::multimodal::splice_media(
                                &in_t, &batch.token_ids, &batch.cu_seqlens, &feats, "image", None,
                            )?.0
                        }
                        _ => in_t.clone(),
                    };
                    ctx.insert(output.clone(), out);
                }
                Operator::Softcap { input, output, cap } => {
                    let in_t = ctx.get(input)?;
                    let scaled = (in_t / *cap as f64)?;
                    let tanhed = scaled.tanh()?;
                    let out = (tanhed * *cap as f64)?;
                    ctx.insert(output.clone(), out);
                }
                Operator::Scale { input, scale, output } => {
                    let in_t = ctx.get(input)?;
                    let out = (in_t * (*scale as f64))?;
                    ctx.insert(output.clone(), out);
                }
                Operator::TensorScale { input, scale_tensor, output } => {
                    let in_t = ctx.get(input)?;
                    let scale_raw = self.get_weight(scale_tensor, &mut local_cache)?.to_device(in_t.device())?;
                    // Align dtype: weight dequant returns F32 but activations may be F16
                    let scale = if scale_raw.dtype() != in_t.dtype() {
                        scale_raw.to_dtype(in_t.dtype())?
                    } else {
                        scale_raw
                    };
                    let out = in_t.broadcast_mul(&scale)?;
                    ctx.insert(output.clone(), out);
                }
                Operator::PleInput {
                    input_ids,
                    text_embeddings,
                    per_layer_token_embd,
                    per_layer_model_proj,
                    per_layer_proj_norm,
                    output,
                } => {
                    let ids_raw = ctx.get(input_ids)?;
                    let table = self.get_weight(per_layer_token_embd, &mut local_cache)?;
                    let (b_sz, seq_len) = ids_raw.dims2()?;
                    let num_tokens = b_sz * seq_len;

                    // HF Gemma4Model.forward replaces multimodal placeholder positions
                    // with pad_token_id (0) and pad_embedding (0) BEFORE computing
                    // per-layer inputs so image/audio soft tokens do not corrupt PLE.
                    let ids = if !media_spans.is_empty() {
                        let mut id_vec: Vec<u32> = ids_raw.flatten_all()?.to_vec1()?;
                        for &(start, len) in &media_spans {
                            let end = (start + len).min(id_vec.len());
                            for slot in &mut id_vec[start..end] {
                                *slot = 0;
                            }
                        }
                        Tensor::from_vec(id_vec, (b_sz, seq_len), ids_raw.device())?
                    } else {
                        ids_raw.clone()
                    };
                    
                    let n_layers = self.meta.as_ref().map(|m| m.n_layers).unwrap_or(35);
                    let ple_dim = self.meta.as_ref().and_then(|m| m.ple_dim).unwrap_or(256);
                    let hidden_dim = self.meta.as_ref().map(|m| m.hidden_dim).unwrap_or(1536);

                    // Host-side slicing / index selection:
                    let lookup_out = if table.device().is_cpu() {
                        let ids_cpu = ids.to_device(&Device::Cpu)?;
                        let ids_flat = ids_cpu.flatten_all()?;
                        let out_flat = table.index_select(&ids_flat, 0)?;
                        let out_cpu = out_flat.reshape((num_tokens, n_layers * ple_dim))?;
                        out_cpu.to_device(&self.device)?
                    } else {
                        let ids_flat = ids.flatten_all()?;
                        let out_flat = table.index_select(&ids_flat, 0)?;
                        out_flat.reshape((num_tokens, n_layers * ple_dim))?
                    };

                    let lookup_out = if lookup_out.dtype() != self.compute_dtype {
                        lookup_out.to_dtype(self.compute_dtype)?
                    } else {
                        lookup_out
                    };

                    let token_identity = lookup_out.reshape((num_tokens, n_layers, ple_dim))?.contiguous()?;
                    let token_identity = (token_identity * ((ple_dim as f64).sqrt()))?;

                    // Context-aware projection: HF `Gemma4TextModel.project_per_layer_inputs`
                    // projects the post-splice `inputs_embeds` (including image/audio features).
                    let text_emb = ctx.get(text_embeddings)?;
                    let text_emb_flat = text_emb.reshape((num_tokens, hidden_dim))?.contiguous()?;
                    let qmatmul_opt = if self.explicit_dequantize {
                        None
                    } else {
                        let cache = self.qmatmul_cache.lock();
                        cache.get(per_layer_model_proj).cloned()
                    };

                    let context_proj = if let Some(qmatmul) = qmatmul_opt {
                        let text_emb_flat_f32 = text_emb_flat.to_dtype(DType::F32)?;
                        let out_f32 = crate::backends::moe::qmatmul_forward_any(&qmatmul, &text_emb_flat_f32)?;
                        out_f32.to_dtype(text_emb_flat.dtype())?
                    } else {
                        let model_proj_w = self.get_weight(per_layer_model_proj, &mut local_cache)?
                            .to_device(&self.device)?;
                        let model_proj_w = if model_proj_w.dtype() != text_emb_flat.dtype() {
                            model_proj_w.to_dtype(text_emb_flat.dtype())?
                        } else {
                            model_proj_w
                        };
                        text_emb_flat.matmul(&model_proj_w.t()?)?
                    };
                    let context_proj = (context_proj / ((hidden_dim as f64).sqrt()))?;
                    let context_proj_reshaped = context_proj.reshape((num_tokens, n_layers, ple_dim))?.contiguous()?;

                    // Apply RMSNorm specifically to the context projection
                    let norm_w = self.get_weight(per_layer_proj_norm, &mut local_cache)?.to_device(&self.device)?;
                    let context_aware = RmsNorm::new(norm_w, 1e-6, is_gemma_hf).forward(&context_proj_reshaped)?;

                    let context_aware_aligned = if context_aware.dtype() != token_identity.dtype() {
                        context_aware.to_dtype(token_identity.dtype())?
                    } else {
                        context_aware
                    };

                    // Combined: (token_identity + context_aware) * (1 / sqrt(2))
                    let combined = ((token_identity + context_aware_aligned)? * (1.0 / 2.0f64.sqrt()))?;

                    ctx.insert(output.clone(), combined);
                }
                Operator::PleLayer {
                    input,
                    per_layer_input,
                    layer_idx,
                    per_layer_input_gate,
                    per_layer_projection,
                    post_per_layer_input_norm,
                    output,
                } => {
                    let in_t = ctx.get(input)?;
                    let (b_sz, seq_len, hidden_dim) = in_t.dims3()?;
                    let num_tokens = b_sz * seq_len;
                    let in_flat = in_t.reshape((num_tokens, hidden_dim))?.contiguous()?;

                    let ple_in = ctx.get(per_layer_input)?;
                    let ple_slice = ple_in.narrow(1, *layer_idx, 1)?.reshape((num_tokens, ()))?.contiguous()?;

                    let qmatmul_gate_opt = if self.explicit_dequantize {
                        None
                    } else {
                        let cache = self.qmatmul_cache.lock();
                        cache.get(per_layer_input_gate).cloned()
                    };

                    let gate_input = if let Some(qmatmul) = qmatmul_gate_opt {
                        let in_flat_f32 = in_flat.to_dtype(DType::F32)?;
                        let out_f32 = crate::backends::moe::qmatmul_forward_any(&qmatmul, &in_flat_f32)?;
                        out_f32.to_dtype(in_flat.dtype())?
                    } else {
                        let gate_w = self.get_weight(per_layer_input_gate, &mut local_cache)?
                            .to_device(in_t.device())?
                            .to_dtype(in_flat.dtype())?;
                        in_flat.matmul(&gate_w.t()?)?
                    };

                    let act_fn = self.meta.as_ref().map(|m| m.hidden_act).unwrap_or(HiddenAct::SiLU);
                    let gate_active = match act_fn {
                        HiddenAct::SiLU => (&gate_input * &candle_nn::ops::sigmoid(&gate_input)?)?,
                        HiddenAct::GeLU => gate_input.gelu()?,
                        HiddenAct::ReLU2 => gate_input.relu()?.sqr()?,
                    };

                    let ple_slice_aligned = if ple_slice.dtype() != gate_active.dtype() {
                        ple_slice.to_dtype(gate_active.dtype())?
                    } else {
                        ple_slice
                    };
                    let gated = gate_active.broadcast_mul(&ple_slice_aligned)?;

                    let qmatmul_proj_opt = if self.explicit_dequantize {
                        None
                    } else {
                        let cache = self.qmatmul_cache.lock();
                        cache.get(per_layer_projection).cloned()
                    };

                    let proj_out = if let Some(qmatmul) = qmatmul_proj_opt {
                        let gated_f32 = gated.to_dtype(DType::F32)?;
                        let out_f32 = crate::backends::moe::qmatmul_forward_any(&qmatmul, &gated_f32)?;
                        out_f32.to_dtype(gated.dtype())?
                    } else {
                        let proj_w = self.get_weight(per_layer_projection, &mut local_cache)?
                            .to_device(in_t.device())?
                            .to_dtype(gated.dtype())?;
                        gated.matmul(&proj_w.t()?)?
                    };

                    let norm_w = self.get_weight(post_per_layer_input_norm, &mut local_cache)?.to_device(in_t.device())?;
                    let proj_normed = RmsNorm::new(norm_w, 1e-6, is_gemma_hf).forward(&proj_out)?;

                    let proj_normed_3d = proj_normed.reshape((b_sz, seq_len, hidden_dim))?.contiguous()?;
                    let proj_normed_3d_aligned = if proj_normed_3d.dtype() != in_t.dtype() {
                        proj_normed_3d.to_dtype(in_t.dtype())?
                    } else {
                        proj_normed_3d
                    };
                    let out = (in_t + proj_normed_3d_aligned)?;
                    ctx.insert(output.clone(), out);
                }
                Operator::ExtractQGate { input, output_q, output_gate, layer_idx } => {
                    let in_t = ctx.get(input)?;
                    let (b_sz, seq_len, dim) = in_t.dims3()?;
                    let head_dim = meta.get_head_dim(*layer_idx);
                    let expected_q = meta.n_heads * head_dim;
                    if dim == expected_q * 2 {
                        // Fused [Q, output_gate] per head (e.g. Qwen 3.5 full-attention layers):
                        // layout is (b_sz, seq_len, n_heads, 2, head_dim).
                        let reshaped = in_t.reshape((b_sz, seq_len, meta.n_heads, 2, head_dim))?;
                        let q = reshaped.narrow(3, 0, 1)?.contiguous()?.reshape((b_sz, seq_len, expected_q))?;
                        let gate = reshaped.narrow(3, 1, 1)?.contiguous()?.reshape((b_sz, seq_len, expected_q))?;
                        ctx.insert(output_q.clone(), q);
                        ctx.insert(output_gate.clone(), gate);
                    } else {
                        ctx.insert(output_q.clone(), in_t);
                    }
                }
                Operator::GatedDeltaNet {
                    input,
                    qkv_weight,
                    gate_weight,
                    conv1d_weight,
                    ssm_a,
                    dt_bias,
                    alpha_weight,
                    beta_weight,
                    norm_weight,
                    out_weight,
                    layer_idx,
                    eps,
                    output,
                } => {
                    let in_t = ctx.get(input)?;
                    let out = crate::backends::deltanet::run_gated_deltanet(
                        crate::backends::deltanet::DeltaNetParams {
                            in_t: &in_t,
                            qkv_weight,
                            gate_weight,
                            conv1d_weight,
                            ssm_a,
                            dt_bias: dt_bias.as_deref(),
                            alpha_weight,
                            beta_weight,
                            norm_weight,
                            out_weight,
                            layer_idx: *layer_idx,
                            eps: *eps,
                            // llama.cpp's GGUF converter reorders linear-attention
                            // value heads into tiled order; HF keeps them grouped.
                            k_heads_tiled: self.weights_from_gguf,
                            seq_ids: &batch.seq_ids,
                            cu_seqlens: &batch.cu_seqlens,
                            decode_seq_slots,
                        },
                        &self.ssm_pool,
                        &mut local_cache,
                        |x, w_name, lc| {
                            let qm_opt = if self.explicit_dequantize {
                                None
                            } else {
                                self.qmatmul_cache.lock().get(w_name).cloned()
                            };
                            if let Some(qm) = qm_opt {
                                let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x.clone() };
                                let (b, m, k) = x_f32.dims3()?;
                                let y = crate::backends::moe::qmatmul_forward_any(&qm, &x_f32.reshape((b * m, k))?)?;
                                let n = y.dim(1)?;
                                Ok(y.reshape((b, m, n))?)
                            } else {
                                let w = self.get_weight(w_name, lc)?.to_device(x.device())?;
                                let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x.clone() };
                                let w_t = if self.pretransposed_matmul_weights.contains(w_name) { w } else { w.t()? };
                                let (b, m, k) = x_al.dims3()?;
                                let y = x_al.reshape((b * m, k))?.matmul(&w_t)?;
                                let n = y.dim(1)?;
                                Ok(y.reshape((b, m, n))?)
                            }
                        },
                        |w_name, lc| self.get_weight(w_name, lc),
                    )?;
                    ctx.insert(output.clone(), out);
                }
                Operator::CausalConv1d { input, weight, bias, silu, state_id, output } => {
                    let x = ctx.get(input)?; // [1, T, C]
                    let dev = x.device().clone();
                    let (_, t, c) = x.dims3()?;
                    let mut resolve = |a: &llm_kernel::aten::AtenArg| -> Result<Tensor> {
                        match a {
                            llm_kernel::aten::AtenArg::Act(n) => ctx.get(n),
                            llm_kernel::aten::AtenArg::Weight(n) => Ok(self.get_weight(n, &mut local_cache)?.to_device(&dev)?),
                            other => Err(anyhow!("causal_conv1d: unsupported tensor argument {other:?}")),
                        }
                    };
                    let w = resolve(weight)?;
                    let w = if w.rank() == 3 { w.squeeze(1)? } else { w }; // [C, K]
                    let w_kc = w.to_dtype(DType::F32)?.t()?.contiguous()?; // [K, C]
                    let b = bias.as_ref().map(&mut resolve).transpose()?;
                    let k = w_kc.dim(0)?;
                    let key = SSM_PRIMITIVE_STATE_BASE + *state_id;
                    // Slots before pools: assigning can grow (replace) the pools.
                    let host_slots;
                    let seqs = match decode_seq_slots {
                        Some(slots) => llm_kernel::ssm_conv::Seqs::Decode { slots },
                        None => {
                            host_slots = self.ssm_pool.lock().assign_slots(&batch.seq_ids)?;
                            llm_kernel::ssm_conv::Seqs::Packed { slots: &host_slots, cu_seqlens: &batch.cu_seqlens }
                        }
                    };
                    let pool = if k > 1 { Some(self.ssm_pool.lock().get_or_init_conv_pool(key, k - 1, c, &dev)?) } else { None };
                    let y = llm_kernel::ssm_conv::causal_conv1d(&x.reshape((t, c))?, &w_kc, b.as_ref(), pool.as_ref(), seqs, *silu)?;
                    ctx.insert(output.clone(), y.reshape((1, t, c))?);
                }
                Operator::GatedDeltaRule { q, k, v, g, beta, l2norm, state_id, output } => {
                    let q = ctx.get(q)?.squeeze(0)?; // [T, Hk, D]
                    let k = ctx.get(k)?.squeeze(0)?;
                    let v = ctx.get(v)?.squeeze(0)?; // [T, Hv, D]
                    let decay = ctx.get(g)?.squeeze(0)?.to_dtype(DType::F32)?.exp()?; // [T, Hv]
                    let beta = ctx.get(beta)?.squeeze(0)?;
                    let dev = q.device().clone();
                    let (_, hv, d) = v.dims3()?;
                    let key = SSM_PRIMITIVE_STATE_BASE + *state_id;
                    let host_slots;
                    let seqs = match decode_seq_slots {
                        Some(slots) => llm_kernel::ssm_conv::Seqs::Decode { slots },
                        None => {
                            host_slots = self.ssm_pool.lock().assign_slots(&batch.seq_ids)?;
                            llm_kernel::ssm_conv::Seqs::Packed { slots: &host_slots, cu_seqlens: &batch.cu_seqlens }
                        }
                    };
                    let pool = self.ssm_pool.lock().get_or_init_rec_pool(key, hv, d, d, &dev)?;
                    // HF checkpoints group value heads per key head (repeat_interleave).
                    let y = crate::backends::deltanet::delta_rule(&pool, seqs, &q, &k, &v, &decay, &beta, *l2norm, false)?;
                    ctx.insert(output.clone(), y.unsqueeze(0)?);
                }
                Operator::Mamba2 {
                    input,
                    ssm_in_weight,
                    conv1d_weight,
                    conv1d_bias,
                    ssm_a,
                    ssm_d,
                    dt_bias,
                    norm_weight,
                    out_weight,
                    layer_idx,
                    eps,
                    output,
                } => {
                    let in_t = ctx.get(input)?;
                    let out = crate::backends::mamba2::run_mamba2(
                        crate::backends::mamba2::Mamba2Params {
                            in_t: &in_t,
                            ssm_in_weight,
                            conv1d_weight,
                            conv1d_bias: conv1d_bias.as_deref(),
                            ssm_a,
                            ssm_d,
                            dt_bias: dt_bias.as_deref(),
                            norm_weight,
                            out_weight,
                            layer_idx: *layer_idx,
                            eps: *eps,
                            seq_ids: &batch.seq_ids,
                            cu_seqlens: &batch.cu_seqlens,
                            decode_seq_slots,
                        },
                        &self.ssm_pool,
                        &mut local_cache,
                        |x, w_name, lc| {
                            let qm_opt = if self.explicit_dequantize {
                                None
                            } else {
                                self.qmatmul_cache.lock().get(w_name).cloned()
                            };
                            if let Some(qm) = qm_opt {
                                let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x.clone() };
                                let (b, m, k) = x_f32.dims3()?;
                                let y = crate::backends::moe::qmatmul_forward_any(&qm, &x_f32.reshape((b * m, k))?)?;
                                let n = y.dim(1)?;
                                Ok(y.reshape((b, m, n))?)
                            } else {
                                let w = self.get_weight(w_name, lc)?.to_device(x.device())?;
                                let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x.clone() };
                                let w_t = if self.pretransposed_matmul_weights.contains(w_name) { w } else { w.t()? };
                                let (b, m, k) = x_al.dims3()?;
                                let y = x_al.reshape((b * m, k))?.matmul(&w_t)?;
                                let n = y.dim(1)?;
                                Ok(y.reshape((b, m, n))?)
                            }
                        },
                        |w_name, lc| self.get_weight(w_name, lc),
                    )?;
                    ctx.insert(output.clone(), out);
                }
                Operator::MoE {
                    input,
                    router_weight,
                    experts,
                    packed_experts,
                    shared_expert,
                    top_k,
                    norm_topk_prob,
                    act,
                    output,
                } => {
                    let in_t = ctx.get(input)?;
                    // Shared/router projection: QMatMul may live on another
                    // device than the activations (partial offload).
                    let proj = |x: &Tensor, w_name: &str, lc: &mut HashMap<String, Tensor>| -> Result<Tensor> {
                        let qm_opt = if self.explicit_dequantize {
                            None
                        } else {
                            self.qmatmul_cache.lock().get(w_name).cloned()
                        };
                        let (b, m, k) = x.dims3()?;
                        let y = if let Some(qm) = qm_opt {
                            let x_f32 = x.to_dtype(DType::F32)?.reshape((b * m, k))?;
                            crate::backends::moe::qmatmul_forward_any(&qm, &x_f32)?
                        } else {
                            let w = self.get_weight(w_name, lc)?.to_device(x.device())?;
                            let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x.clone() };
                            let w_t = if self.pretransposed_matmul_weights.contains(w_name) { w } else { w.t()? };
                            x_al.reshape((b * m, k))?.matmul(&w_t)?
                        };
                        let n = y.dim(1)?;
                        Ok(y.reshape((b, m, n))?)
                    };
                    let out = if let Some(packed) = packed_experts {
                        use crate::backends::moe::ExpertMats;
                        let mat = |n: &str| -> Option<ExpertMats<'_>> {
                            if let Some(v) = self.moe_split_experts.get(n) {
                                return Some(ExpertMats::Split(v.as_slice()));
                            }
                            self.quantized_weights
                                .get(n)
                                .filter(|qt| crate::backends::moe::qtensor_supports_fused_cuda_moe(qt))
                                .map(ExpertMats::Stacked)
                        };
                        let mats = match (mat(&packed.gate_exps), mat(&packed.up_exps), mat(&packed.down_exps)) {
                            (Some(g), Some(u), Some(d)) => Some((g, u, d)),
                            _ => None,
                        };
                        crate::backends::moe::run_packed_moe(
                            &in_t,
                            router_weight,
                            packed,
                            shared_expert.as_ref(),
                            *top_k,
                            *norm_topk_prob,
                            *act,
                            &mut local_cache,
                            mats,
                            moe_exec_opts(),
                            proj,
                            |w_name, lc| self.get_weight(w_name, lc),
                        )?
                    } else {
                        crate::backends::moe::run_moe(
                            &in_t,
                            router_weight,
                            experts,
                            shared_expert.as_ref(),
                            *top_k,
                            *norm_topk_prob,
                            *act,
                            |x, w_name| proj(x, w_name, &mut local_cache),
                        )?
                    };
                    ctx.insert(output.clone(), out);
                }
                Operator::Aten { target, args, kwargs, outputs } => {
                    crate::backends::aten::execute(
                        target,
                        args,
                        kwargs,
                        outputs,
                        ctx.activations_mut(),
                        &dev,
                        total_tokens,
                        |w_name| Ok(self.get_weight(w_name, &mut local_cache)?.to_device(&dev)?),
                    )?;
                }
                ir_op => {
                    let handled = crate::backends::ir_ops::try_execute_ir_op(
                        ir_op,
                        ctx.activations_mut(),
                        |w_name| self.get_weight(w_name, &mut local_cache),
                    )?;
                    if !handled {
                        return Err(anyhow!("Unsupported operator in forward_pass: {:?}", ir_op));
                    }
                }
            }

            if std::env::var_os("LLM_DEBUG_NAN").is_some() {
                let out_name = match op {
                    Operator::Embed { output, .. }
                    | Operator::RMSNorm { output, .. }
                    | Operator::MatMul { output, .. }
                    | Operator::PagedAttention { output, .. }
                    | Operator::Activation { output, .. }
                    | Operator::Mul { output, .. }
                    | Operator::Add { output, .. }
                    | Operator::Scale { output, .. }
                    | Operator::Softcap { output, .. }
                    | Operator::TensorScale { output, .. }
                    | Operator::GatedDeltaNet { output, .. }
                    | Operator::MoE { output, .. } => Some(output.as_str()),
                    _ => None,
                };
                if let Some(oname) = out_name {
                    if let Ok(t) = ctx.get(oname) {
                        if let Ok(v) = t.to_dtype(DType::F32).and_then(|x| x.flatten_all()?.to_vec1::<f32>()) {
                            if let Some(pos) = v.iter().position(|x| !x.is_finite()) {
                                eprintln!(
                                    "[LLM_DEBUG_NAN] FIRST non-finite at op #{idx} ({oname}, shape={:?}, dtype={:?}): val={} at flat_idx={pos}",
                                    t.dims(), t.dtype(), v[pos]
                                );
                                break;
                            }
                        }
                    }
                }
            }

            // Debug aid: LLM_DUMP_ACTS=<file.safetensors> LLM_DUMP_MATCH=<a,b>
            // saves matching activations of the FIRST forward pass.
            if let Some(dump) = dump_acts.as_mut() {
                for o in op.output_names() {
                    if dump.0.iter().any(|m| o.contains(m.as_str())) {
                        if let Ok(t) = ctx.get(&o) {
                            dump.1.insert(o.clone(), t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?);
                        }
                    }
                }
            }
            if let Some(t0) = profile_t_op_start {
                let cat = profile_operator_category(op);
                *profile_stage_times.entry(cat).or_insert(Duration::ZERO) += t0.elapsed();
            }

            // Evict tensors that are no longer needed
            for key in &evict_plan[idx] {
                ctx.remove(key);
            }
        }

            Ok(())
        };

        let make_fresh_ctx = |tokens_in: Tensor| -> Result<ExecContext> {
            let mut ctx = ExecContext::new();
            ctx.insert("input_ids".to_string(), tokens_in);
            if meta.has_vision_encoder {
                ctx.insert("pixel_values".to_string(), Tensor::zeros((1, 1), self.compute_dtype, &dev)?);
            }
            if meta.has_audio_encoder {
                ctx.insert("audio_values".to_string(), Tensor::zeros((1, 1), self.compute_dtype, &dev)?);
            }
            Ok(ctx)
        };

        // Pure decode step eligibility (1 new token per sequence, no media prefill).
        let is_pure_decode = !profile_step
            && !has_dump
            && total_tokens == num_seqs
            && num_seqs > 0
            && batch.is_prefill.iter().all(|&p| !p)
            && batch.media.iter().all(|m| m.images.is_empty() && m.audio.is_empty());

        let is_whole_cuda_graph = is_pure_decode
            && self.cuda_graph_eligible
            && !self.decode_graphs.lock().is_disabled();
        self.segment_graphs.lock().reap_disabled(&self.device);
        let is_segmented_cuda_graph = is_pure_decode
            && !self.cuda_graph_eligible
            && !self.cuda_graph_segments.is_empty()
            && !self.segment_graphs.lock().is_disabled();

        let logits = if is_whole_cuda_graph {
            let before: Vec<usize> = batch.seq_ids.iter().map(|&s| kv_cache.get_seq_len(s)).collect();
            let seq_slots = if self.has_ssm_ops {
                self.ssm_pool.lock().assign_slots(&batch.seq_ids)?
            } else {
                Vec::new()
            };
            let host = crate::backends::cuda_graph::DecodeStepHostInputs::build(
                &batch.token_ids,
                &batch.block_tables,
                &before,
                seq_slots,
            )?;
            let paged_gen = self.ensure_paged_kv_pools(meta, host.max_block + 1)?;
            let pool_gen = paged_gen ^ self.ssm_pool.lock().pool_gen().rotate_left(32);
            let mut cache = self.decode_graphs.lock();
            let captured = if let Some(out) = cache.try_replay(&host, pool_gen)? {
                Some(out)
            } else if cache.should_capture(&host) {
                match cache.warmup_and_capture(&dev, &host, pool_gen, |ids, pos, ps, ss| {
                    let mut ctx = make_fresh_ctx(ids.clone())?;
                    run_op_range(&mut ctx, 0..graph.ops.len(), Some(pos), Some(ps), ss)?;
                    ctx.get("logits")
                }) {
                    Ok(out) => Some(out),
                    // Capture needs extra VRAM for the graph's own activations.
                    // Out of memory there is not a reason to fail the request:
                    // release every captured graph and run this step eagerly.
                    Err(e) if format!("{e:?}").contains("OUT_OF_MEMORY") => {
                        tracing::warn!("CUDA graph capture ran out of VRAM ({e}); releasing captured graphs, running this step eagerly");
                        dev.synchronize()?;
                        cache.clear();
                        crate::backends::cuda_graph::trim_graph_memory(&dev);
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            if let Some(out) = captured {
                out
            } else {
                drop(cache);
                let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
                let paged_step = flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?;
                let seq_slots_t = if !host.seq_slots.is_empty() {
                    Some(Tensor::from_vec(host.seq_slots, num_seqs, &dev)?)
                } else {
                    None
                };
                let mut ctx = make_fresh_ctx(tokens_t)?;
                run_op_range(&mut ctx, 0..graph.ops.len(), None, Some(&paged_step), seq_slots_t.as_ref())?;
                ctx.get("logits")?
            }
        } else if is_segmented_cuda_graph {
            let before: Vec<usize> = batch.seq_ids.iter().map(|&s| kv_cache.get_seq_len(s)).collect();
            let seq_slots = if self.has_ssm_ops {
                self.ssm_pool.lock().assign_slots(&batch.seq_ids)?
            } else {
                Vec::new()
            };
            let host = crate::backends::cuda_graph::DecodeStepHostInputs::build(
                &batch.token_ids,
                &batch.block_tables,
                &before,
                seq_slots,
            )?;
            let paged_gen = self.ensure_paged_kv_pools(meta, host.max_block + 1)?;
            let pool_gen = paged_gen ^ self.ssm_pool.lock().pool_gen().rotate_left(32);
            let should_cap = self.segment_graphs.lock().should_capture(&host);
            if should_cap {
                self.segment_graphs.lock().prepare_step(&dev, &host)?;
                let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
                let eager_paged_step = flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?;
                let eager_seq_slots = if !host.seq_slots.is_empty() {
                    Some(Tensor::from_vec(host.seq_slots.clone(), num_seqs, &dev)?)
                } else {
                    None
                };
                let mut ctx = make_fresh_ctx(tokens_t)?;
                for seg in &self.cuda_graph_segments {
                    match seg {
                        crate::backends::cuda_graph::ExecSegment::Eager { op_idx } => {
                            run_op_range(
                                &mut ctx,
                                *op_idx..(*op_idx + 1),
                                None,
                                Some(&eager_paged_step),
                                eager_seq_slots.as_ref(),
                            )?;
                        }
                        crate::backends::cuda_graph::ExecSegment::CaptureSafe {
                            seg_idx,
                            start_op,
                            end_op,
                            live_ins,
                            live_outs,
                        } => {
                            let mut in_tensors = Vec::with_capacity(live_ins.len());
                            for name in live_ins {
                                in_tensors.push((name.clone(), ctx.get(name)?));
                            }
                            let outs = self.segment_graphs.lock().run_or_capture_segment(
                                &dev,
                                &host,
                                pool_gen,
                                *seg_idx,
                                &in_tensors,
                                live_outs,
                                |in_bufs, ids, pos, ps, ss| {
                                    let mut sub_ctx = make_fresh_ctx(ids.clone())?;
                                    for (n, t) in in_bufs {
                                        sub_ctx.insert(n.clone(), t.clone());
                                    }
                                    run_op_range(&mut sub_ctx, *start_op..*end_op, Some(pos), Some(ps), ss)?;
                                    live_outs
                                        .iter()
                                        .map(|n| Ok((n.clone(), sub_ctx.get(n)?)))
                                        .collect()
                                },
                            )?;
                            for (n, t) in outs {
                                ctx.insert(n, t);
                            }
                        }
                    }
                }
                ctx.get("logits")?
            } else {
                let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
                let paged_step = flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?;
                let seq_slots_t = if !host.seq_slots.is_empty() {
                    Some(Tensor::from_vec(host.seq_slots, num_seqs, &dev)?)
                } else {
                    None
                };
                let mut ctx = make_fresh_ctx(tokens_t)?;
                run_op_range(&mut ctx, 0..graph.ops.len(), None, Some(&paged_step), seq_slots_t.as_ref())?;
                ctx.get("logits")?
            }
        } else {
            let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
            let paged_step = if self.use_paged_kv {
                let before: Vec<usize> = batch.seq_ids.iter().map(|&s| kv_cache.get_seq_len(s)).collect();
                Some(flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?)
            } else {
                None
            };
            let seq_slots_t = if is_pure_decode && self.has_ssm_ops {
                let slots = self.ssm_pool.lock().assign_slots(&batch.seq_ids)?;
                Some(Tensor::from_vec(slots, num_seqs, &dev)?)
            } else {
                None
            };
            let mut ctx = make_fresh_ctx(tokens_t)?;
            run_op_range(&mut ctx, 0..graph.ops.len(), None, paged_step.as_ref(), seq_slots_t.as_ref())?;
            ctx.get("logits")?
        };

        if let (Some((_, acts)), Ok(path)) = (dump_acts.take(), std::env::var("LLM_DUMP_ACTS")) {
            candle_core::safetensors::save(&acts, &path)?;
            eprintln!("[LLM_DUMP_ACTS] wrote {} tensors to {path}", acts.len());
        }
        if profile_step {
            profile_stage_times.insert("01_op_loop_total", profile_t_op_loop_start.elapsed());
        }
        let profile_t_post_loop_start = Instant::now();

        // Update sequence lengths in KV cache after all layers have processed the batch
        for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
            let start_offset = batch.cu_seqlens[i] as usize;
            let end_offset = batch.cu_seqlens[i+1] as usize;
            let num_tokens = end_offset - start_offset;
            let seq_len_before = kv_cache.get_seq_len(seq_id);
            kv_cache.set_seq_len(seq_id, seq_len_before + num_tokens);
        }

        // Extract logits for next token prediction.
        //
        // `logits` is `(1, total_tokens, vocab)` — the whole batch packed as a
        // single row (see the `input_ids` construction above). Each sequence's
        // next-token logits live at the ABSOLUTE token-axis position of that
        // sequence's LAST token, i.e. `cu_seqlens[i + 1] - 1`, not at a shared
        // `seq_len - 1` offset (which was only ever correct when every sequence
        // in the batch had the same length).

        // One row per sequence: the logits at each sequence's LAST token.
        let rows = if logits.dim(1)? == num_seqs {
            logits.squeeze(0)?
        } else {
            for i in 0..num_seqs {
                if batch.cu_seqlens[i + 1] == batch.cu_seqlens[i] {
                    return Err(anyhow!(
                        "forward_pass: sequence at batch index {i} has zero tokens - cannot extract next-token logits"
                    ));
                }
            }
            let last: Vec<u32> = (0..num_seqs).map(|i| batch.cu_seqlens[i + 1] - 1).collect();
            let idx = Tensor::from_vec(last, num_seqs, logits.device())?;
            logits.squeeze(0)?.index_select(&idx, 0)?
        };
        // Argmax on the device for every row (NaN-free rows; NaN logits are a
        // model bug surfaced elsewhere); only `num_seqs` ids cross to the host.
        let mut next_tokens: Vec<TokenId> = rows.to_dtype(DType::F32)?.argmax(candle_core::D::Minus1)?.to_dtype(DType::U32)?.to_vec1::<u32>()?;
        // Rows with sampling params are drawn on the device in one batch.
        let sampled_rows: Vec<usize> = (0..num_seqs).filter(|&i| matches!(batch.sampling.get(i), Some(Some(_)))).collect();
        if !sampled_rows.is_empty() {
            let idx = Tensor::from_vec(sampled_rows.iter().map(|&i| i as u32).collect::<Vec<_>>(), sampled_rows.len(), rows.device())?;
            let sub = rows.index_select(&idx, 0)?;
            let params: Vec<SampleParams> = sampled_rows.iter().filter_map(|&i| batch.sampling[i].clone()).collect();
            let hist: Vec<Vec<TokenId>> = sampled_rows.iter().map(|&i| batch.penalty_tokens.get(i).cloned().unwrap_or_default()).collect();
            let drawn = crate::backends::gpu_sampler::sample_rows(&sub, &params, &hist)?;
            for (k, &i) in sampled_rows.iter().enumerate() {
                next_tokens[i] = drawn[k];
            }
        }
        // Full rows only for sequences that sample on the host.
        let wanted: Vec<u32> = (0..num_seqs as u32)
            .filter(|&i| batch.need_logits.is_empty() || batch.need_logits.get(i as usize).copied().unwrap_or(true))
            .collect();
        let batch_logits: Vec<Vec<f32>> = if wanted.is_empty() {
            vec![Vec::new(); num_seqs]
        } else {
            let idx = Tensor::from_vec(wanted.clone(), wanted.len(), rows.device())?;
            let fetched = rows.index_select(&idx, 0)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let mut out = vec![Vec::new(); num_seqs];
            for (k, row) in wanted.into_iter().zip(fetched) {
                out[k as usize] = row;
            }
            out
        };

        if profile_step {
            profile_stage_times.insert("02_post_loop_logits_argmax", profile_t_post_loop_start.elapsed());
            let total = profile_t_entry.elapsed();
            let mut rows: Vec<(&str, Duration)> = profile_stage_times.into_iter().collect();
            rows.sort_by_key(|(name, _)| *name);
            eprintln!(
                "[LLM_PROFILE_STEP] seqs={} total_tokens={} total={:.3}ms",
                num_seqs, total_tokens, total.as_secs_f64() * 1000.0
            );
            for (name, dur) in &rows {
                eprintln!(
                    "[LLM_PROFILE_STEP]   {name:<28} {:>8.3}ms ({:>5.1}%)",
                    dur.as_secs_f64() * 1000.0,
                    100.0 * dur.as_secs_f64() / total.as_secs_f64().max(1e-9)
                );
            }
        }

        Ok(BatchOutput {
            seq_ids: batch.seq_ids.clone(),
            next_tokens,
            logits: Some(batch_logits),
        })
    }

    fn sample(&self, logits: &[f32], params: &SampleParams, token_history: &[TokenId]) -> Result<TokenId> {
        sample_logits(logits, params, token_history)
    }

    fn kv_cache_config(&self) -> KvCacheConfig {
        self.kv_config
    }
}

/// The half dtype an F32-expanded tensor came from: BF16 or F16 if every
/// value round-trips exactly (e.g. a GGUF F16 tensor candle widened to F32),
/// else `fallback` for genuinely F32 data.
fn native_half_dtype(t: &Tensor, fallback: DType) -> Result<DType> {
    for dt in [DType::F16, DType::BF16] {
        let back = t.to_dtype(dt)?.to_dtype(DType::F32)?;
        let exact = back.eq(t)?.to_dtype(DType::F32)?.min_all()?.to_scalar::<f32>()? == 1.0;
        if exact {
            return Ok(dt);
        }
    }
    Ok(fallback)
}

fn is_float_dtype(d: DType) -> bool {
    matches!(d, DType::F16 | DType::BF16 | DType::F32)
}

/// BF16 if this device computes a BF16 GEMM correctly, else F32. A real
/// probe, not a device-name table: covers any CUDA arch / Metal GPU.
fn probe_bf16_matmul(device: &Device) -> DType {
    let ok = (|| -> Result<bool> {
        let a = Tensor::arange(0f32, 64., device)?.reshape((8, 8))?;
        let want = a.matmul(&a.t()?)?;
        let got = a.to_dtype(DType::BF16)?.matmul(&a.t()?.to_dtype(DType::BF16)?)?.to_dtype(DType::F32)?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        let err = (want - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(err.is_finite() && err <= 1e-2 * scale)
    })();
    if matches!(ok, Ok(true)) { DType::BF16 } else { DType::F32 }
}

/// A mono 16-bit PCM WAV of `samples` zero samples at 16 kHz, used only to
/// probe the audio encoder's output length at load time.
fn silent_wav_16k(samples: u32) -> Vec<u8> {
    let data_len = samples * 2;
    let mut w = Vec::with_capacity(44 + data_len as usize);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data_len).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // mono
    w.extend_from_slice(&16_000u32.to_le_bytes()); // sample rate
    w.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    w.extend_from_slice(&2u16.to_le_bytes()); // block align
    w.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data_len.to_le_bytes());
    w.resize(44 + data_len as usize, 0);
    w
}

/// Groups of resident-weight `MatMul`s that read the same input, for one
/// batched Vulkan submit: leader op index -> follower op indices. A follower
/// must come before anything rewrites the shared input, and logits
/// projections (whose input is sliced per sequence first) never join a group.
fn vulkan_matmul_groups(ops: &[Operator], resident: impl Fn(&str) -> bool) -> HashMap<usize, Vec<usize>> {
    const WINDOW: usize = 16;
    let is_logits = |o: &str| o == "logits" || o == "raw_logits";
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut taken = vec![false; ops.len()];
    for (i, op) in ops.iter().enumerate() {
        let Operator::MatMul { input, weight, output, .. } = op else { continue };
        if taken[i] || is_logits(output) || !resident(weight) {
            continue;
        }
        let mut followers = Vec::new();
        for (j, later) in ops.iter().enumerate().skip(i + 1).take(WINDOW) {
            if followers.len() + 1 >= llm_kernel::VK_MATMUL_MAX_BATCH {
                break;
            }
            if let Operator::MatMul { input: ij, weight: wj, output: oj, .. } = later {
                if ij == input && !taken[j] && !is_logits(oj) && resident(wj) {
                    followers.push(j);
                    taken[j] = true;
                }
            }
            if later.output_names().iter().any(|o| o == input) {
                break;
            }
        }
        if !followers.is_empty() {
            groups.insert(i, followers);
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Tensor, Device};

    #[test]
    fn vulkan_matmul_groups_share_input_until_rewritten() {
        let mm = |i: &str, w: &str, o: &str| Operator::MatMul { input: i.into(), weight: w.into(), bias: None, output: o.into() };
        let norm = |i: &str, o: &str| Operator::RMSNorm { input: i.into(), weight: "nw".into(), output: o.into(), eps: 1e-6 };
        let ops = vec![
            norm("x", "h"),
            mm("h", "q", "q_out"),
            mm("h", "k", "k_out"),
            mm("h", "cpu_only", "c_out"),
            mm("h", "v", "v_out"),
            norm("q_out", "h"), // rewrites `h`: later readers see a new tensor
            mm("h", "gate", "g_out"),
            mm("h", "up", "u_out"),
            mm("h", "lm", "logits"),
        ];
        let g = vulkan_matmul_groups(&ops, |w| w != "cpu_only");
        assert_eq!(g.get(&1), Some(&vec![2, 4]));
        assert_eq!(g.get(&6), Some(&vec![7]));
        assert_eq!(g.len(), 2, "{g:?}");
    }

    #[test]
    fn test_hadamard_orthogonal() {
        let d = 128;
        let h_vec = generate_hadamard_orthogonal(d);
        assert_eq!(h_vec.len(), d * d);
        
        let dev = &Device::Cpu;
        let h_tensor = Tensor::from_vec(h_vec, (d, d), dev).unwrap();
        let h_t = h_tensor.t().unwrap();
        let identity = h_tensor.matmul(&h_t).unwrap();
        
        let identity_expected = Tensor::eye(d, DType::F32, dev).unwrap();
        let diff = (identity - identity_expected).unwrap().abs().unwrap();
        let max_diff = diff.max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(max_diff < 1e-4, "Hadamard matrix is not orthogonal: max diff = {}", max_diff);
    }

    #[test]
    fn test_kv_quantization_q8() {
        let dev = &Device::Cpu;
        let x = Tensor::from_slice(&[1.0f32, -2.0, 3.5, -4.0, 0.5, 0.0], (1, 1, 1, 6), dev).unwrap();
        
        let (u8_tensor, scale) = quantize(&x, KvDtype::Q8, DType::F32).unwrap();
        let deq = dequantize(&u8_tensor, &scale, KvDtype::Q8, DType::F32).unwrap();
        
        let diff = (&x - &deq).unwrap().abs().unwrap();
        let max_diff = diff.max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(max_diff < 0.1, "Q8 quantization loss too high: max diff = {}", max_diff);
    }

    #[test]
    fn test_kv_quantization_q4() {
        let dev = &Device::Cpu;
        let x = Tensor::from_slice(&[1.0f32, -2.0, 3.5, -4.0, 0.5, 0.0], (1, 1, 1, 6), dev).unwrap();
        
        let (u8_tensor, scale) = quantize(&x, KvDtype::Q4, DType::F32).unwrap();
        let deq = dequantize(&u8_tensor, &scale, KvDtype::Q4, DType::F32).unwrap();
        
        let diff = (&x - &deq).unwrap().abs().unwrap();
        let max_diff = diff.max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(max_diff < 0.7, "Q4 quantization loss too high: max diff = {}", max_diff);
    }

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
