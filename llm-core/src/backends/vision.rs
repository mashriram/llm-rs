use std::path::Path;
use std::collections::HashMap;
use anyhow::{Result, anyhow, Context};
use candle_core::{Tensor, Device, DType};

/// Vision-tower FFN activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionAct {
    /// tanh-approximated GELU (`gelu_pytorch_tanh`).
    Gelu,
    /// `x * sigmoid(1.702 * x)`.
    GeluQuick,
    Silu,
}

impl VisionAct {
    fn apply(self, x: &Tensor) -> Result<Tensor> {
        Ok(match self {
            VisionAct::Gelu => x.gelu()?,
            VisionAct::GeluQuick => (x * candle_nn::ops::sigmoid(&(x * 1.702)?)?)?,
            VisionAct::Silu => x.silu()?,
        })
    }
}

pub struct VisionEncoder {
    weights: HashMap<String, Tensor>,
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub projection_dim: usize,
    pub spatial_merge_size: usize,
    pub is_deepstack_layers: Vec<bool>,
    /// Per-channel RGB normalization mean/std read from GGUF
    /// `clip.vision.image_mean`/`image_std` or HF `preprocessor_config.json` /
    /// `processor_config.json` (defaults to `[0.5; 3]` when absent).
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Resolved once at load time from an unambiguous (non-square) weight -
    /// see `load`'s own doc comment on why a square weight's orientation
    /// can't be determined from its shape alone.
    transpose_square_weights: bool,
    /// Encoder FFN activation. GGUF mmprojs declare it via `clip.use_gelu` /
    /// `clip.use_silu` (llama.cpp's convention: `use_gelu = false` means
    /// QuickGELU, e.g. Granite Vision's SigLIP). Absent keys keep tanh-GELU.
    ffn_act: VisionAct,
    /// A vision path exported from the original HF implementation
    /// (`scripts/export_aten_ir.py vision`); when present, `encode` runs it.
    ir_graph: Option<crate::backends::aten::AtenGraph>,
    /// `clip.vision.feature_layer` (GGUF) / HF config's equivalent - a
    /// LLaVA-NeXT-style "multi-layer feature" convention where the
    /// projector consumes CONCATENATED hidden states from several
    /// intermediate encoder layers, not just the final one. Not currently
    /// implemented (see `encode`'s own check) - stored only so load-time
    /// detection can fail with a clear, accurate error instead of a
    /// confusing shape-mismatch crash deeper in the forward pass.
    feature_layers: Option<Vec<usize>>,
}

/// Computes the sum-of-squares reduction in F32 regardless of input dtype -
/// same fix already applied to every other RMSNorm in this codebase (see
/// `attention.rs`'s `RmsNorm::forward`/`rms_norm_no_scale`). Squaring F16
/// activations and summing across `hidden_dim` real values easily exceeds
/// F16's ~65504 max (confirmed real: this is the same class of bug already
/// fixed for the main decoder's RMSNorm and the audio encoder's softplus),
/// silently producing `Inf`/`NaN` instead of a real normalized value.
fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = if orig_dtype == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
    let s = x_f32.sqr()?;
    let sum = s.sum_keepdim(candle_core::D::Minus1)?;
    let last_dim = x_f32.dim(candle_core::D::Minus1)?;
    let mean = (sum / (last_dim as f64))?;
    let norm = (mean + eps)?.sqrt()?;
    let x_normed = x_f32.broadcast_div(&norm)?;
    let x_normed = if orig_dtype == DType::F32 { x_normed } else { x_normed.to_dtype(orig_dtype)? };
    let weight = if weight.dtype() != x_normed.dtype() { weight.to_dtype(x_normed.dtype())? } else { weight.clone() };
    Ok(x_normed.broadcast_mul(&weight)?)
}

/// Parameterless RMSNorm (`x / sqrt(mean(x^2) + eps)`), computed in F32 to avoid F16 overflow.
fn rms_norm_no_scale(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = if orig_dtype == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
    let s = x_f32.sqr()?;
    let sum = s.sum_keepdim(candle_core::D::Minus1)?;
    let last_dim = x_f32.dim(candle_core::D::Minus1)?;
    let mean = (sum / (last_dim as f64))?;
    let norm = (mean + eps)?.sqrt()?;
    let x_normed = x_f32.broadcast_div(&norm)?;
    if orig_dtype == DType::F32 { Ok(x_normed) } else { Ok(x_normed.to_dtype(orig_dtype)?) }
}

/// An exported vision graph: `path` itself (`*.ir.json`), or `vision.ir.json`
/// in `path` (a directory) or next to it.
fn find_vision_ir(path: &Path) -> Option<std::path::PathBuf> {
    if path.is_file() && path.to_string_lossy().ends_with(".ir.json") {
        return Some(path.to_path_buf());
    }
    let dir = if path.is_dir() { Some(path) } else { path.parent() };
    dir.map(|d| d.join("vision.ir.json")).filter(|p| p.is_file())
}

impl VisionEncoder {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        tracing::info!("Loading vision encoder mmproj / weights from {:?}", path);

        if let Some(json) = find_vision_ir(path) {
            let g = crate::backends::aten::AtenGraph::load(&json, device)?;
            let image_size = g.meta_usize("image_size")
                .ok_or_else(|| anyhow!("{}: meta.image_size missing", json.display()))?;
            tracing::info!("Using exported vision graph {} ({} ops, {image_size}px)", json.display(), g.ir.graph.ops.len());
            return Ok(Self {
                weights: HashMap::new(),
                image_size,
                patch_size: 0,
                hidden_dim: 0,
                num_layers: 0,
                num_heads: 0,
                projection_dim: 0,
                spatial_merge_size: 1,
                is_deepstack_layers: Vec::new(),
                // The graph takes [0, 1] RGB; normalization is inside it.
                image_mean: [0.0; 3],
                image_std: [1.0; 3],
                transpose_square_weights: false,
                feature_layers: None,
                ffn_act: VisionAct::Gelu,
                ir_graph: Some(g),
            });
        }


        let mut raw_weights = HashMap::new();
        let mut image_size = 768;
        let mut patch_size = 16;
        let mut hidden_dim = 1024;
        let mut num_layers = 24;
        let mut num_heads = 16;
        let mut projection_dim = 2560;
        // Known spatial_merge_size by family (verified against upstream configs):
        //   Qwen2-VL family: 2
        //   Gemma-4 vision (SigLIP-derived): 1
        //   default when metadata absent: 1 (safe: produces MORE tokens than needed, never fewer)
        let mut spatial_merge_size = 1;
        let mut is_deepstack_layers = vec![false; 24];
        let mut image_mean = [0.5f32; 3];
        let mut image_std = [0.5f32; 3];
        let mut ffn_act = VisionAct::Gelu;
        let mut has_gguf_norm = false;
        let mut feature_layers: Option<Vec<usize>> = None;

        let is_gguf = path.is_file() && path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.to_lowercase() == "gguf").unwrap_or(false);

        if is_gguf {
            let mut file = std::fs::File::open(path)
                .context(format!("Failed to open mmproj GGUF file: {:?}", path))?;
            let model = candle_core::quantized::gguf_file::Content::read(&mut file)
                .context("Failed to read GGUF mmproj content")?;

            let get_metadata_u32 = |key: &str| -> Option<u32> {
                match model.metadata.get(key) {
                    Some(candle_core::quantized::gguf_file::Value::U8(v)) => Some(*v as u32),
                    Some(candle_core::quantized::gguf_file::Value::I8(v)) => Some(*v as u32),
                    Some(candle_core::quantized::gguf_file::Value::U16(v)) => Some(*v as u32),
                    Some(candle_core::quantized::gguf_file::Value::I16(v)) => Some(*v as u32),
                    Some(candle_core::quantized::gguf_file::Value::U32(v)) => Some(*v),
                    Some(candle_core::quantized::gguf_file::Value::I32(v)) => Some(*v as u32),
                    Some(candle_core::quantized::gguf_file::Value::U64(v)) => Some(*v as u32),
                    Some(candle_core::quantized::gguf_file::Value::I64(v)) => Some(*v as u32),
                    _ => None,
                }
            };

            if let Some(v) = get_metadata_u32("clip.vision.image_size") { image_size = v as usize; }
            if let Some(v) = get_metadata_u32("clip.vision.patch_size") { patch_size = v as usize; }
            if let Some(v) = get_metadata_u32("clip.vision.embedding_length") { hidden_dim = v as usize; }
            if let Some(v) = get_metadata_u32("clip.vision.block_count") { num_layers = v as usize; }
            if let Some(v) = get_metadata_u32("clip.vision.attention.head_count") { num_heads = v as usize; }
            if let Some(v) = get_metadata_u32("clip.vision.projection_dim") { projection_dim = v as usize; }
            if let Some(v) = get_metadata_u32("clip.vision.spatial_merge_size") { spatial_merge_size = v as usize; }

            let get_metadata_f32_3 = |key: &str| -> Option<[f32; 3]> {
                match model.metadata.get(key) {
                    Some(candle_core::quantized::gguf_file::Value::Array(arr)) if arr.len() >= 3 => {
                        let mut out = [0.0f32; 3];
                        for (dst, val) in out.iter_mut().zip(arr.iter().take(3)) {
                            *dst = match val {
                                candle_core::quantized::gguf_file::Value::F32(f) => *f,
                                candle_core::quantized::gguf_file::Value::F64(f) => *f as f32,
                                _ => return None,
                            };
                        }
                        Some(out)
                    }
                    _ => None,
                }
            };
            if let Some(m) = get_metadata_f32_3("clip.vision.image_mean") {
                image_mean = m;
                has_gguf_norm = true;
            }
            if let Some(s) = get_metadata_f32_3("clip.vision.image_std") {
                image_std = s;
                has_gguf_norm = true;
            }
            let get_bool = |key: &str| match model.metadata.get(key) {
                Some(candle_core::quantized::gguf_file::Value::Bool(b)) => Some(*b),
                _ => None,
            };
            match (get_bool("clip.use_silu"), get_bool("clip.use_gelu")) {
                (Some(true), _) => ffn_act = VisionAct::Silu,
                (_, Some(true)) => ffn_act = VisionAct::Gelu,
                (_, Some(false)) => ffn_act = VisionAct::GeluQuick,
                _ => {}
            }

            // See `feature_layers`'s own doc comment: a real, confirmed
            // cause of a confusing shape-mismatch crash (e.g. IBM Granite
            // Vision 3.3: its projector's real input dim, 4608, is
            // `hidden_dim * len(feature_layer)` - 4 concatenated
            // intermediate layers, NOT a spatial 2x2 patch merge - but the
            // `spatial_merge_size` auto-detection heuristic below can't
            // distinguish the two just from "input_dim % hidden_dim == 0
            // with an integer sqrt", since 4 satisfies both). Reading this
            // key lets that heuristic defer to the real explanation instead
            // of guessing wrong.
            feature_layers = match model.metadata.get("clip.vision.feature_layer") {
                Some(candle_core::quantized::gguf_file::Value::Array(arr)) => {
                    let layers: Vec<usize> = arr.iter().filter_map(|v| match v {
                        candle_core::quantized::gguf_file::Value::U32(x) => Some(*x as usize),
                        candle_core::quantized::gguf_file::Value::I32(x) => Some(*x as usize),
                        candle_core::quantized::gguf_file::Value::U8(x) => Some(*x as usize),
                        candle_core::quantized::gguf_file::Value::I8(x) => Some(*x as usize),
                        _ => None,
                    }).collect();
                    if layers.len() > 1 { Some(layers) } else { None }
                }
                _ => None,
            };

            is_deepstack_layers = match model.metadata.get("clip.vision.is_deepstack_layers") {
                Some(candle_core::quantized::gguf_file::Value::Array(arr)) => {
                    arr.iter().map(|v| match v {
                        candle_core::quantized::gguf_file::Value::Bool(b) => *b,
                        _ => false,
                    }).collect()
                }
                _ => vec![false; num_layers],
            };

            let cpu = Device::Cpu;
            // Determine the working dtype: F32 on CPU for numerical accuracy,
            // F16 on GPU for throughput. The vision encoder always computes on the
            // target device, so we dequantize directly there.
            let vision_dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };
            for name in model.tensor_infos.keys() {
                // Only load vision/projector tensors (`v.*` and `mm.*`) from combined
                // multimodal mmproj GGUF files — skipping `a.*` audio tensors avoids
                // duplicating ~500 MB+ of audio weights inside VisionEncoder VRAM.
                if !name.starts_with("v.") && !name.starts_with("mm.") {
                    continue;
                }
                // Skip quantization scale/min/max tensors (input_max, input_min, output_max, output_min)
                // These are calibration tensors from quantized models, not actual weights.
                let last_part = name.rsplit('.').next().unwrap_or("");
                if matches!(last_part, "input_max" | "input_min" | "output_max" | "output_min") {
                    continue;
                }
                let qtensor = model.tensor(&mut file, name, &cpu)
                    .context(format!("Failed to load mmproj tensor {}", name))?;
                let tensor = qtensor.dequantize(&cpu)
                    .context(format!("Failed to dequantize mmproj tensor {}", name))?
                    .to_dtype(vision_dtype)?
                    .to_device(device)?;
                raw_weights.insert(name.clone(), tensor);
            }
        } else {
            // Load from Safetensors onto CPU first, then upload ONLY vision/projector
            // tensors to `device` so we never duplicate the entire LLM in GPU VRAM.
            let cpu = Device::Cpu;
            let is_vision_key = |k: &str| {
                k.contains("vision")
                    || k.contains("visual")
                    || k.contains("patch_embedding")
                    || k.contains("position_embedding")
                    || k.contains("multi_modal_projector")
            };
            let loaded = crate::loader::safetensors::load_filtered(path, &cpu, is_vision_key)?;

            let vision_dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };
            for (k, v) in loaded {
                raw_weights.insert(k, v.to_dtype(vision_dtype)?.to_device(device)?);
            }

            // If config.json is present in the parent or same folder, parse it
            let config_json = if path.is_dir() {
                Some(path.join("config.json"))
            } else if let Some(parent) = path.parent() {
                Some(parent.join("config.json"))
            } else {
                None
            };

            if let Some(ref conf_path) = config_json {
                if conf_path.exists() {
                    if let Ok(meta) = crate::model::config::parse_config(conf_path) {
                        image_size = meta.vision_image_size.unwrap_or(image_size);
                        patch_size = meta.vision_patch_size.unwrap_or(patch_size);
                        hidden_dim = meta.vision_hidden_dim.unwrap_or(hidden_dim);
                        num_layers = meta.vision_num_layers.unwrap_or(num_layers);
                        num_heads = meta.vision_num_heads.unwrap_or(num_heads);
                        projection_dim = meta.vision_projection_dim.unwrap_or(projection_dim);
                        spatial_merge_size = meta.spatial_merge_size.unwrap_or(spatial_merge_size);
                        is_deepstack_layers = meta.is_deepstack_layers.unwrap_or_else(|| vec![false; num_layers]);
                    }
                }
            }
        }

        // Read HF `preprocessor_config.json` / `processor_config.json` sidecars
        // when present in the model directory so image normalization (`image_mean`,
        // `image_std`) and processor defaults (`size`, `patch_size`, `merge_size`)
        // come from the checkpoint itself instead of hardcoded defaults.
        let model_dir = if path.is_dir() { Some(path) } else { path.parent() };
        if let Some(dir) = model_dir {
            for fname in ["preprocessor_config.json", "processor_config.json"] {
                let Ok(contents) = std::fs::read_to_string(dir.join(fname)) else { continue };
                let Ok(root) = serde_json::from_str::<serde_json::Value>(&contents) else { continue };
                let cfg = root.get("image_processor").unwrap_or(&root);

                let parse_f32_3 = |key: &str| -> Option<[f32; 3]> {
                    let arr = cfg.get(key)?.as_array()?;
                    if arr.len() < 3 { return None; }
                    Some([
                        arr[0].as_f64()? as f32,
                        arr[1].as_f64()? as f32,
                        arr[2].as_f64()? as f32,
                    ])
                };
                if !has_gguf_norm {
                    if let Some(m) = parse_f32_3("image_mean") { image_mean = m; }
                    if let Some(s) = parse_f32_3("image_std") { image_std = s; }
                }
                if !is_gguf {
                    if let Some(sz) = cfg.get("size") {
                        let parsed = sz.as_u64()
                            .or_else(|| sz.get("height").and_then(|v| v.as_u64()))
                            .or_else(|| sz.get("shortest_edge").and_then(|v| v.as_u64()))
                            .or_else(|| sz.get("longest_edge").and_then(|v| v.as_u64()));
                        if let Some(v) = parsed { image_size = v as usize; }
                    }
                    if let Some(v) = cfg.get("patch_size").and_then(|v| v.as_u64()) {
                        patch_size = v as usize;
                    }
                    if let Some(v) = cfg.get("merge_size").and_then(|v| v.as_u64()) {
                        spatial_merge_size = v as usize;
                    }
                }
                break;
            }
        }

        let mut weights = normalize_vision_tensors(raw_weights, num_layers, device)?;

        // Shape-driven CLIP/SigLIP GGUF MLP orientation fix:
        // `llama.cpp`'s CLIP GGUF converter names `fc1` (hidden -> inter) as
        // `v.blk.i.ffn_down` (`[inter, hidden]` in Candle) and `fc2` (inter -> hidden)
        // as `v.blk.i.ffn_up` (`[hidden, inter]` in Candle) — the reverse of
        // standard `[out, in]` convention. When `ffn_gate` is absent and
        // `ffn_up.weight` is `[hidden_dim, inter]` while `ffn_down.weight` is
        // `[inter, hidden_dim]` (consistent with `[out, in]` files where
        // `ffn_down` is actually `fc1` and `ffn_up` is `fc2`), swap them!
        if hidden_dim > 0 {
            let needs_ffn_swap = (
                weights.get("vision.layers.0.ffn_gate.weight"),
                weights.get("vision.layers.0.ffn_up.weight"),
                weights.get("vision.layers.0.ffn_down.weight"),
                weights.get("vision.layers.0.ffn_down.bias"),
            );
            let do_swap = match needs_ffn_swap {
                (None, Some(up_w), Some(down_w), Some(down_b)) => {
                    let up_d = up_w.dims();
                    let dn_d = down_w.dims();
                    up_d.len() == 2 && dn_d.len() == 2
                        && up_d[0] == hidden_dim && up_d[1] > hidden_dim
                        && dn_d[0] == up_d[1] && dn_d[1] == hidden_dim
                        && down_b.elem_count() == dn_d[0]
                }
                _ => false,
            };
            if do_swap {
                tracing::info!("Detected CLIP/SigLIP GGUF swapped ffn_down(fc1)/ffn_up(fc2) weights; swapping to canonical up/down order.");
                for i in 0..num_layers {
                    let up_wk = format!("vision.layers.{i}.ffn_up.weight");
                    let dn_wk = format!("vision.layers.{i}.ffn_down.weight");
                    if let (Some(u), Some(d)) = (weights.remove(&up_wk), weights.remove(&dn_wk)) {
                        weights.insert(up_wk, d);
                        weights.insert(dn_wk, u);
                    }
                    let up_bk = format!("vision.layers.{i}.ffn_up.bias");
                    let dn_bk = format!("vision.layers.{i}.ffn_down.bias");
                    let ub = weights.remove(&up_bk);
                    let db = weights.remove(&dn_bk);
                    if let Some(d) = db { weights.insert(up_bk, d); }
                    if let Some(u) = ub { weights.insert(dn_bk, u); }
                }
            }
        }

        // Prefer deriving spatial_merge_size from the projector's own input
        // dimension over trusting a GGUF metadata key. Confirmed via a real
        // Qwen2-VL-2B-Instruct mmproj file that `clip.vision.spatial_merge_size`
        // is simply absent from real-world exports, which silently left this
        // at the hardcoded default of 1 and caused a matmul shape-mismatch
        // crash on the very first real forward pass (projector expected
        // hidden_dim * merge_size^2 input, e.g. 1280*4=5120, but got the
        // un-merged 1280). The projector's weight shape is ground truth for
        // what the model actually needs — this is metadata (the model file
        // itself), just not a metadata *key* — so use it whenever it cleanly
        // resolves, falling back to the config/GGUF-key value otherwise.
        // Skipped when `feature_layers` is set: a `dim % hidden_dim == 0`
        // ratio with an integer square root is ALSO exactly what N
        // concatenated intermediate-layer feature maps produce (confirmed
        // real: IBM Granite Vision 3.3's projector input is `hidden_dim * 4`
        // from 4 concatenated layers, not a 2x2 spatial merge) - the two
        // explanations are indistinguishable from this ratio alone, and
        // `feature_layers`'s own presence is the more direct, reliable
        // signal when both are available.
        if feature_layers.is_none() {
            if let Some(proj_w) = weights.get("projector.0.weight") {
                if hidden_dim > 0 {
                    for &dim in &[proj_w.dim(0)?, proj_w.dim(proj_w.rank().saturating_sub(1))?] {
                        if dim > hidden_dim && dim % hidden_dim == 0 {
                            let ratio = dim / hidden_dim;
                            let candidate = (ratio as f64).sqrt().round() as usize;
                            if candidate >= 1 && candidate * candidate == ratio {
                                spatial_merge_size = candidate;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // `linear()`'s shape-only orientation heuristic (`[out,in]` vs
        // `[in,out]`) is fundamentally ambiguous for a SQUARE weight matrix
        // (both dims equal `in_dim`) - confirmed real, not theoretical: this
        // family's own Q/K/V/attn_out weights are square whenever
        // `embed_dim == embed_dim` (trivially, every file checked so far).
        // Resolve it ONCE per file instead of guessing per-call: `ffn_up`'s
        // weight is never square in practice (MLP hidden dim != embed dim
        // for every real transformer), so its orientation - determined the
        // same way `linear()` already determines it for any non-square
        // weight, just against the known `hidden_dim` instead of a runtime
        // `x` - tells us this FILE's convention, which this format has
        // confirmed (see `linear`'s own doc comment) is consistent within
        // one file even though it differs BETWEEN files/export tools.
        let transpose_square_weights = weights.get("vision.layers.0.ffn_up.weight")
            .and_then(|w| {
                let dims = w.dims();
                if dims.len() != 2 || hidden_dim == 0 {
                    return None;
                }
                if dims[1] == hidden_dim {
                    Some(true) // [out, in] - square weights need transposing too
                } else if dims[0] == hidden_dim {
                    Some(false) // [in, out] - square weights need no transpose
                } else {
                    None
                }
            })
            // No usable reference tensor (e.g. zero layers, or `hidden_dim`
            // unknown) - fall back to the old per-call guess for square
            // weights (transpose-first), no worse than before this fix.
            .unwrap_or(true);

        // Fuse separate Q/K/V projection weights into one `attn_qkv.weight`
        // now that this file's real orientation is known - see
        // `normalize_vision_tensors`'s own doc comment for why this can't
        // happen there (it doesn't know `hidden_dim`, needed to disambiguate
        // a square Q/K/V weight) and for the real bug this fixes (a
        // hardcoded dim-1 concat silently produced garbage for any file
        // using the `[out,in]` convention).
        let vision_dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };
        for layer_idx in 0..num_layers {
            let q_key = format!("vision.layers.{}.attn_q.weight", layer_idx);
            let k_key = format!("vision.layers.{}.attn_k.weight", layer_idx);
            let v_key = format!("vision.layers.{}.attn_v.weight", layer_idx);
            if let (Some(q), Some(k), Some(v)) = (weights.get(&q_key), weights.get(&k_key), weights.get(&v_key)) {
                // `transpose_square_weights=true` means this file's
                // convention is `[out, in]` (output axis = dim 0);
                // `false` means `[in, out]` (output axis = dim 1). Stacking
                // three independent output projections that share the same
                // input must concatenate along whichever axis is REALLY the
                // output axis for this file, not a hardcoded one.
                let concat_axis = if transpose_square_weights { 0 } else { 1 };
                let qkv = Tensor::cat(&[q, k, v], concat_axis)?;
                weights.insert(format!("vision.layers.{}.attn_qkv.weight", layer_idx), qkv);
                weights.remove(&q_key);
                weights.remove(&k_key);
                weights.remove(&v_key);

                // A missing fused bias (not every checkpoint has one) needs
                // a correctly-shaped zero vector - `out_dim` is on whichever
                // axis is the output axis, same logic as the weight merge.
                let bias_key = format!("vision.layers.{}.attn_qkv.bias", layer_idx);
                if !weights.contains_key(&bias_key) {
                    let qkv_w = weights.get(&format!("vision.layers.{}.attn_qkv.weight", layer_idx))
                        .ok_or_else(|| anyhow!("attn_qkv.weight for layer {} was just inserted but is missing", layer_idx))?;
                    let out_dim = qkv_w.dim(concat_axis)?;
                    weights.insert(bias_key, Tensor::zeros(out_dim, vision_dtype, device)?);
                }
            }
        }

        Ok(Self {
            weights,
            image_size,
            patch_size,
            hidden_dim,
            num_layers,
            num_heads,
            projection_dim,
            spatial_merge_size,
            is_deepstack_layers,
            image_mean,
            image_std,
            transpose_square_weights,
            feature_layers,
            ffn_act,
            ir_graph: None,
        })
    }

    pub fn encode(&self, pixel_values: &Tensor) -> Result<Tensor> {
        if let Some(g) = &self.ir_graph {
            let x = pixel_values.to_dtype(DType::F32)?;
            let mut out = g.run(HashMap::from([("image".to_string(), x)]))?;
            let feats = out.remove(0);
            // Exported features are [tokens, hidden] or [1, tokens, hidden].
            return Ok(if feats.rank() == 2 { feats.unsqueeze(0)? } else { feats });
        }
        // The tower computes in its own weight dtype, whatever activation
        // dtype the text model uses.
        let pixel_values = &match self.weights.values().find(|w| w.dtype().is_float()).map(|w| w.dtype()) {
            Some(dt) if dt != pixel_values.dtype() => pixel_values.to_dtype(dt)?,
            _ => pixel_values.clone(),
        };
        // Multi-layer feature selection (LLaVA-NeXT `vision_feature_layer`
        // as a list) is a hard requirement of the projector's input width -
        // validate every requested index up front so an out-of-range value
        // fails clearly instead of silently producing a narrower tensor.
        if let Some(layers) = &self.feature_layers {
            if let Some(&bad) = layers.iter().find(|&&l| l > self.num_layers) {
                anyhow::bail!(
                    "clip.vision.feature_layer index {} exceeds this encoder's {} blocks \
                     (indices count completed blocks: 0 = embeddings, {} = final block)",
                    bad, self.num_layers, self.num_layers,
                );
            }
        }
        let _device = pixel_values.device();
        let _dtype = pixel_values.dtype();

        // 1. Patch Embedding (Conv2D: patch_embed.weight shape [hidden_dim, 3, patch_size, patch_size])
        let patch_emb_w = self.weights.get("vision.patch_embed.weight")
            .ok_or_else(|| anyhow!("vision.patch_embed.weight weight not found"))?;
        let patch_emb_b = self.weights.get("vision.patch_embed.bias");

        let mut x = pixel_values.conv2d(patch_emb_w, 0, self.patch_size, 1, 1)?;

        if let Some(bias) = patch_emb_b {
            let out_c = x.dim(1)?;
            if bias.elem_count() == out_c {
                let bias_reshaped = bias.reshape((1, out_c, 1, 1))?;
                x = x.broadcast_add(&bias_reshaped)?;
            } else {
                tracing::warn!("Skipping non-matching patch_embed bias: out_c={out_c}, bias elem_count={}", bias.elem_count());
            }
        }

        // Reshape [1, hidden_dim, H_out, W_out] -> [1, hidden_dim, patches] -> [1, patches, hidden_dim]
        let (b, c, h, w) = x.dims4()?;
        let num_patches = h * w;
        // `.contiguous()` is required here, not optional: `permute` only changes
        // strides, and when a model has no `vision.pos_embed.weight` (e.g.
        // Qwen2-VL, which uses rotary position embeddings for its vision
        // encoder instead of an absolute position table), the `broadcast_add`
        // below that would otherwise produce a contiguous tensor never runs -
        // `x` flows straight into `candle_nn::ops::layer_norm` still permuted,
        // which candle rejects with "Non contiguous layernorm is not
        // implemented" (confirmed via a real Qwen2-VL-2B forward pass).
        x = x.reshape((b, c, num_patches))?.permute((0, 2, 1))?.contiguous()?;

        // 2. Add Positional Embedding (pos_embed.weight shape [num_patches, hidden_dim] or [2, 10240, hidden_dim])
        if let Some(pos_emb) = self.weights.get("vision.pos_embed.weight") {
            let pos_shape = pos_emb.shape();
            if pos_shape.dims().len() == 3 && pos_shape.dims()[0] == 2 {
                // Factorized 2D position embedding lookup
                let y_table = pos_emb.get(0)?.narrow(0, 0, h)?; // Shape [h, c]
                let x_table = pos_emb.get(1)?.narrow(0, 0, w)?; // Shape [w, c]
                let y_reshaped = y_table.reshape((h, 1, c))?;
                let x_reshaped = x_table.reshape((1, w, c))?;
                let grid_pos = y_reshaped.broadcast_add(&x_reshaped)?; // Shape [h, w, c]
                let pos_to_add = grid_pos.reshape((1, num_patches, c))?;
                x = x.broadcast_add(&pos_to_add)?;
            } else if pos_shape.dims().len() >= 2 && pos_shape.dim(pos_shape.rank() - 1).unwrap_or(0) == c {
                // 1D learned absolute position embedding table [N, hidden_dim]
                let pos_len = pos_emb.dim(0)?;
                let pos_to_add = if pos_len > num_patches {
                    pos_emb.narrow(0, 0, num_patches)?
                } else {
                    pos_emb.clone()
                };
                if pos_to_add.dim(0)? == num_patches {
                    x = x.broadcast_add(&pos_to_add.reshape((1, num_patches, c))?)?;
                }
            }
        }

        // Fuyu/Unified Bypass: if num_layers is 0, we bypass the trunk entirely and project directly!
        if self.num_layers == 0 {
            // Direct projection
            if let Some(mm_0_w) = self.weights.get("projector.0.weight") {
                let mm_0_b = self.weights.get("projector.0.bias");
                x = linear(&x, mm_0_w, self.transpose_square_weights)?;
                if let Some(b) = mm_0_b {
                    x = x.broadcast_add(b)?;
                }
            }
            return Ok(x);
        }

        // 3. ViT Block Layers
        let mut deepstack_outputs = Vec::new();
        let head_dim = self.hidden_dim / self.num_heads;
        // Weight-driven Gemma-4-style ViT detection: layers that carry
        // `attn_post_norm` + `attn_q_norm`/`attn_k_norm` apply parameterless
        // RMSNorm to V, use attention scale 1.0, and apply parameterless
        // RMSNorm before the projector when `vision.post_ln.weight` is absent.
        let has_post_norm_vit = self.weights.contains_key("vision.layers.0.attn_post_norm.weight");
        let scale = if has_post_norm_vit { 1.0 } else { 1.0 / (head_dim as f64).sqrt() };
        // Determine working dtype from the patch embedding weight
        let work_dtype = patch_emb_w.dtype();

        // Generic 2D spatial RoPE for ViT encoders that have no learned absolute
        // position embedding table (e.g. Qwen2-VL, Qwen2.5-VL, Pixtral).
        let rope_2d: Option<(Tensor, Tensor)> = if !self.weights.contains_key("vision.pos_embed.weight")
            && head_dim >= 4
            && head_dim % 4 == 0
        {
            let half_d = head_dim / 2;
            let quarter_d = half_d / 2;
            let theta = 10000.0f32;
            let inv_freq: Vec<f32> = (0..quarter_d)
                .map(|k| 1.0 / theta.powf((2 * k) as f32 / half_d as f32))
                .collect();
            let mut cos_v = Vec::with_capacity(num_patches * head_dim);
            let mut sin_v = Vec::with_capacity(num_patches * head_dim);
            for r in 0..h {
                for col in 0..w {
                    let mut angles = Vec::with_capacity(half_d);
                    for &f in &inv_freq {
                        angles.push(r as f32 * f);
                    }
                    for &f in &inv_freq {
                        angles.push(col as f32 * f);
                    }
                    // NeoX half-split layout: [cos(a), cos(a)], [sin(a), sin(a)]
                    for &a in angles.iter().chain(angles.iter()) {
                        cos_v.push(a.cos());
                        sin_v.push(a.sin());
                    }
                }
            }
            let cos_t = Tensor::from_vec(cos_v, (1, 1, num_patches, head_dim), x.device())?
                .to_dtype(work_dtype)?;
            let sin_t = Tensor::from_vec(sin_v, (1, 1, num_patches, head_dim), x.device())?
                .to_dtype(work_dtype)?;
            Some((cos_t, sin_t))
        } else {
            None
        };

        // HF `hidden_states` tuple convention (confirmed against
        // transformers' `LlavaNextModel.get_image_features`): index 0 is the
        // embedding output before any block, index `i` is the RAW output
        // after `i` blocks (no post-layernorm - that applies only to
        // `last_hidden_state`). Captured by index here, concatenated in the
        // config's own list order (not sorted) after the loop.
        let mut captured: HashMap<usize, Tensor> = HashMap::new();
        let wants = |idx: usize| self.feature_layers.as_ref().is_some_and(|l| l.contains(&idx));
        if wants(0) {
            captured.insert(0, x.to_dtype(work_dtype)?);
        }

        for i in 0..self.num_layers {
            // LayerNorm 1
            let ln1_w = self.weights.get(&format!("vision.layers.{}.ln1.weight", i))
                .ok_or_else(|| anyhow!("vision.layers.{}.ln1.weight not found", i))?;
            let ln1_b = self.weights.get(&format!("vision.layers.{}.ln1.bias", i));
            let x_ln1 = if let Some(bias) = ln1_b {
                candle_nn::ops::layer_norm(&x, ln1_w, bias, 1e-6)?
            } else {
                rms_norm(&x, ln1_w, 1e-6)?
            };

            // Self Attention QKV
            let qkv_w = self.weights.get(&format!("vision.layers.{}.attn_qkv.weight", i))
                .ok_or_else(|| anyhow!("vision.layers.{}.attn_qkv.weight not found", i))?;
            let qkv_b = self.weights.get(&format!("vision.layers.{}.attn_qkv.bias", i));

            let mut qkv = linear(&x_ln1, qkv_w, self.transpose_square_weights)?;
            if let Some(bias) = qkv_b {
                qkv = qkv.broadcast_add(bias)?;
            }
            let qkv_chunks = qkv.chunk(3, 2)?;
            let mut q = qkv_chunks[0].reshape((1, num_patches, self.num_heads, head_dim))?.permute((0, 2, 1, 3))?;
            let mut k = qkv_chunks[1].reshape((1, num_patches, self.num_heads, head_dim))?.permute((0, 2, 1, 3))?;
            let mut v = qkv_chunks[2].reshape((1, num_patches, self.num_heads, head_dim))?.permute((0, 2, 1, 3))?;

            // QK-Norm (and parameterless V-Norm when post-norm ViT layout is present)
            let q_norm_w = self.weights.get(&format!("vision.layers.{}.attn_q_norm.weight", i));
            let k_norm_w = self.weights.get(&format!("vision.layers.{}.attn_k_norm.weight", i));
            if let (Some(qw), Some(kw)) = (q_norm_w, k_norm_w) {
                q = rms_norm(&q, qw, 1e-6)?;
                k = rms_norm(&k, kw, 1e-6)?;
                if has_post_norm_vit {
                    v = rms_norm_no_scale(&v, 1e-6)?;
                }
            }

            // Apply generic 2D spatial RoPE (NeoX half-split) when no learned pos_embed is present
            if let Some((ref cos_2d, ref sin_2d)) = rope_2d {
                let half_d = head_dim / 2;
                let rotate_half = |t: &Tensor| -> Result<Tensor> {
                    let t1 = t.narrow(3, 0, half_d)?;
                    let t2 = t.narrow(3, half_d, half_d)?;
                    Ok(Tensor::cat(&[&t2.neg()?, &t1], 3)?)
                };
                let q_dt = q.dtype();
                let cos_a = cos_2d.to_dtype(q_dt)?;
                let sin_a = sin_2d.to_dtype(q_dt)?;
                q = (q.broadcast_mul(&cos_a)? + rotate_half(&q)?.broadcast_mul(&sin_a)?)?;
                k = (k.broadcast_mul(&cos_a)? + rotate_half(&k)?.broadcast_mul(&sin_a)?)?;
            }

            let attn_weights = (q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
            let attn_probs = candle_nn::ops::softmax(&attn_weights, candle_core::D::Minus1)?;
            let attn_out = attn_probs.matmul(&v.contiguous()?)?;

            let attn_out = attn_out.permute((0, 2, 1, 3))?.contiguous()?.reshape((1, num_patches, self.hidden_dim))?;

            // Output projection
            let out_w = self.weights.get(&format!("vision.layers.{}.attn_out.weight", i))
                .ok_or_else(|| anyhow!("vision.layers.{}.attn_out.weight not found", i))?;
            let out_b = self.weights.get(&format!("vision.layers.{}.attn_out.bias", i));
            let mut attn_out_proj = linear(&attn_out, out_w, self.transpose_square_weights)?.to_dtype(work_dtype)?;
            if let Some(bias) = out_b {
                attn_out_proj = attn_out_proj.broadcast_add(&bias.to_dtype(work_dtype)?)?;
            }

            // Apply post-attention norm if present (Gemma-4 style)
            if let Some(post_norm_w) = self.weights.get(&format!("vision.layers.{}.attn_post_norm.weight", i)) {
                attn_out_proj = rms_norm(&attn_out_proj, &post_norm_w.to_dtype(work_dtype)?, 1e-6)?;
            }

            x = (x.to_dtype(work_dtype)? + attn_out_proj)?;

            // LayerNorm 2
            let ln2_w = self.weights.get(&format!("vision.layers.{}.ln2.weight", i))
                .ok_or_else(|| anyhow!("vision.layers.{}.ln2.weight not found", i))?;
            let ln2_b = self.weights.get(&format!("vision.layers.{}.ln2.bias", i));
            let x_ln2 = if let Some(bias) = ln2_b {
                candle_nn::ops::layer_norm(&x, ln2_w, bias, 1e-6)?
            } else {
                rms_norm(&x, ln2_w, 1e-6)?
            };

            // MLP (Gated GeGLU or Standard)
            let ffn_up_w = self.weights.get(&format!("vision.layers.{}.ffn_up.weight", i))
                .ok_or_else(|| anyhow!("vision.layers.{}.ffn_up.weight not found", i))?;
            let ffn_up_b = self.weights.get(&format!("vision.layers.{}.ffn_up.bias", i));
            let ffn_down_w = self.weights.get(&format!("vision.layers.{}.ffn_down.weight", i))
                .ok_or_else(|| anyhow!("vision.layers.{}.ffn_down.weight not found", i))?;
            let ffn_down_b = self.weights.get(&format!("vision.layers.{}.ffn_down.bias", i));

            let ffn_gate_w = self.weights.get(&format!("vision.layers.{}.ffn_gate.weight", i));
            let ffn_gate_b = self.weights.get(&format!("vision.layers.{}.ffn_gate.bias", i));

            let mlp = if let Some(gate_w) = ffn_gate_w {
                // Gated MLP (GeGLU)
                let up = add_bias_if_matching(linear(&x_ln2, ffn_up_w, self.transpose_square_weights)?, ffn_up_b, "ffn_up")?;
                let gate = add_bias_if_matching(linear(&x_ln2, gate_w, self.transpose_square_weights)?, ffn_gate_b, "ffn_gate")?;
                let gate_act = self.ffn_act.apply(&gate)?;
                (gate_act * up)?
            } else {
                // Standard MLP
                let up = add_bias_if_matching(linear(&x_ln2, ffn_up_w, self.transpose_square_weights)?, ffn_up_b, "ffn_up")?;
                self.ffn_act.apply(&up)?
            };

            let mut mlp_out = add_bias_if_matching(
                linear(&mlp, ffn_down_w, self.transpose_square_weights)?.to_dtype(work_dtype)?,
                ffn_down_b.map(|b| b.to_dtype(work_dtype)).transpose()?.as_ref(),
                "ffn_down",
            )?;

            // Apply post-FFN norm if present (Gemma-4 style)
            if let Some(post_norm_w) = self.weights.get(&format!("vision.layers.{}.ffn_post_norm.weight", i)) {
                mlp_out = rms_norm(&mlp_out, &post_norm_w.to_dtype(work_dtype)?, 1e-6)?;
            }

            x = (x.to_dtype(work_dtype)? + mlp_out)?;

            if wants(i + 1) {
                captured.insert(i + 1, x.clone());
            }

            // DeepStack integration
            if self.is_deepstack_layers.get(i).copied().unwrap_or(false) {
                let merged = spatial_merge(&x, self.spatial_merge_size)?;
                
                let ds_norm_w = self.weights.get(&format!("deepstack.{}.norm.weight", i))
                    .ok_or_else(|| anyhow!("deepstack.{}.norm.weight not found", i))?;
                let ds_norm_b = self.weights.get(&format!("deepstack.{}.norm.bias", i));
                let ds_fc1_w = self.weights.get(&format!("deepstack.{}.fc1.weight", i))
                    .ok_or_else(|| anyhow!("deepstack.{}.fc1.weight not found", i))?;
                let ds_fc1_b = self.weights.get(&format!("deepstack.{}.fc1.bias", i));
                let ds_fc2_w = self.weights.get(&format!("deepstack.{}.fc2.weight", i))
                    .ok_or_else(|| anyhow!("deepstack.{}.fc2.weight not found", i))?;
                let ds_fc2_b = self.weights.get(&format!("deepstack.{}.fc2.bias", i));

                let ds_norm = if let Some(bias) = ds_norm_b {
                    candle_nn::ops::layer_norm(&merged, ds_norm_w, bias, 1e-6)?
                } else {
                    rms_norm(&merged, ds_norm_w, 1e-6)?
                };

                let mut ds_fc1 = linear(&ds_norm, ds_fc1_w, self.transpose_square_weights)?;
                if let Some(bias) = ds_fc1_b {
                    ds_fc1 = ds_fc1.broadcast_add(bias)?;
                }
                let ds_fc1 = ds_fc1.gelu()?;

                let mut ds_fc2 = linear(&ds_fc1, ds_fc2_w, self.transpose_square_weights)?;
                if let Some(bias) = ds_fc2_b {
                    ds_fc2 = ds_fc2.broadcast_add(bias)?;
                }

                deepstack_outputs.push(ds_fc2);
            }
        }

        // 4. Post LN & Projector
        let x_ln = if let Some(layers) = &self.feature_layers {
            let parts = layers.iter()
                .map(|l| captured.get(l).cloned().ok_or_else(|| anyhow!("feature layer {} was not captured", l)))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&parts, candle_core::D::Minus1)?
        } else if let Some(post_ln_w) = self.weights.get("vision.post_ln.weight") {
            let post_ln_b = self.weights.get("vision.post_ln.bias");
            if let Some(bias) = post_ln_b {
                candle_nn::ops::layer_norm(&x, post_ln_w, bias, 1e-6)?
            } else {
                rms_norm(&x, post_ln_w, 1e-6)?
            }
        } else if has_post_norm_vit {
            rms_norm_no_scale(&x, 1e-6)?
        } else {
            x.clone()
        };

        // Spatial Merge final output
        let merged = spatial_merge(&x_ln, self.spatial_merge_size)?;

        // Main Projector (supports both 1-layer and 2-layer MLP projectors)
        let mm_0_w = self.weights.get("projector.0.weight")
            .ok_or_else(|| anyhow!("projector.0.weight not found"))?;
        let mm_0_b = self.weights.get("projector.0.bias");
 
        let mut proj = linear(&merged, mm_0_w, self.transpose_square_weights)?;
        if let Some(b) = mm_0_b {
            proj = proj.broadcast_add(b)?;
        }
 
        if let Some(mm_2_w) = self.weights.get("projector.2.weight") {
            let mm_2_b = self.weights.get("projector.2.bias");
            proj = proj.gelu()?;
            proj = linear(&proj, mm_2_w, self.transpose_square_weights)?;
            if let Some(b) = mm_2_b {
                proj = proj.broadcast_add(b)?;
            }
        }

        if !deepstack_outputs.is_empty() {
            let mut all_tensors = vec![proj];
            all_tensors.extend(deepstack_outputs);
            let out = Tensor::cat(&all_tensors, 2)?;
            Ok(out)
        } else {
            Ok(proj)
        }
    }
}

fn spatial_merge(x: &Tensor, merge_size: usize) -> Result<Tensor> {
    if merge_size <= 1 {
        return Ok(x.clone());
    }
    let (b, n_patches, dim) = x.dims3()?;
    let grid_size = (n_patches as f64).sqrt() as usize;
    let new_grid_size = grid_size / merge_size;

    let x_reshaped = x.reshape((b, new_grid_size, merge_size, new_grid_size, merge_size, dim))?;
    let x_permuted = x_reshaped.permute((0, 1, 3, 2, 4, 5))?;
    let merged = x_permuted.reshape((b, new_grid_size * new_grid_size, merge_size * merge_size * dim))?;
    Ok(merged)
}

fn normalize_vision_tensors(
    raw: HashMap<String, Tensor>,
    num_layers: usize,
    _device: &Device,
) -> Result<HashMap<String, Tensor>> {
    let mut normalized = HashMap::new();

    // 1. Identify format: check if keys follow GGUF mmproj naming conventions
    let is_gguf = raw.keys().any(|k| k.starts_with("v.") || k.starts_with("mm."));

    if is_gguf {
        for (k, v) in raw {
            if k == "v.patch_embd.weight" {
                normalized.insert("vision.patch_embed.weight".to_string(), v);
            } else if k == "v.patch_embd.bias" {
                normalized.insert("vision.patch_embed.bias".to_string(), v);
            } else if k == "v.position_embd.weight" {
                normalized.insert("vision.pos_embed.weight".to_string(), v);
            } else if k == "v.post_ln.weight" {
                normalized.insert("vision.post_ln.weight".to_string(), v);
            } else if k == "v.post_ln.bias" {
                normalized.insert("vision.post_ln.bias".to_string(), v);
            } else if k == "mm.input_projection.weight" || k == "mm.0.weight" {
                normalized.insert("projector.0.weight".to_string(), v);
            } else if k == "mm.input_projection.bias" || k == "mm.0.bias" {
                normalized.insert("projector.0.bias".to_string(), v);
            } else if k == "mm.2.weight" {
                normalized.insert("projector.2.weight".to_string(), v);
            } else if k == "mm.2.bias" {
                normalized.insert("projector.2.bias".to_string(), v);
            } else if k.starts_with("v.blk.") {
                // e.g. v.blk.0.ln1.weight  OR  v.blk.0.attn_post_norm.weight
                let parts: Vec<&str> = k.split('.').collect();
                // Skip quantization calibration tensors (e.g. v.blk.0.attn_k.input_max)
                let last = parts.last().copied().unwrap_or("");
                if matches!(last, "input_max" | "input_min" | "output_max" | "output_min") {
                    continue;
                }
                if parts.len() >= 5 {
                    let layer_opt = parts[2].parse::<usize>();
                    if let Ok(layer) = layer_opt {
                        let component = parts[3];
                        let param = parts[4];
                        // Skip relative position bias (not used in our forward pass)
                        if component.ends_with("_rel") {
                            continue;
                        }
                        let norm_key = format!("vision.layers.{}.{}.{}", layer, component, param);
                        normalized.insert(norm_key, v);
                    }
                }
            } else if k.starts_with("v.deepstack.") {
                // e.g. v.deepstack.5.norm.weight
                let parts: Vec<&str> = k.split('.').collect();
                if parts.len() >= 5 {
                    let layer: usize = parts[2].parse()?;
                    let component = parts[3];
                    let param = parts[4];
                    let norm_key = format!("deepstack.{}.{}.{}", layer, component, param);
                    normalized.insert(norm_key, v);
                }
            }
        }
    } else {
        // HF Format
        // Group q/k/v weights to merge them into a single attn_qkv tensor
        let mut q_weights = HashMap::new();
        let mut k_weights = HashMap::new();
        let mut v_weights = HashMap::new();
        let mut q_biases = HashMap::new();
        let mut k_biases = HashMap::new();
        let mut v_biases = HashMap::new();

        for (k, v) in raw {
            if k.contains("patch_embedding.weight") {
                normalized.insert("vision.patch_embed.weight".to_string(), v);
            } else if k.contains("patch_embedding.bias") {
                normalized.insert("vision.patch_embed.bias".to_string(), v);
            } else if k.contains("position_embedding.weight") {
                normalized.insert("vision.pos_embed.weight".to_string(), v);
            } else if k.contains("post_layernorm.weight") {
                normalized.insert("vision.post_ln.weight".to_string(), v);
            } else if k.contains("post_layernorm.bias") {
                normalized.insert("vision.post_ln.bias".to_string(), v);
            } else if k.contains("multi_modal_projector.linear_1.weight") || k.contains("multi_modal_projector.0.weight") {
                normalized.insert("projector.0.weight".to_string(), v);
            } else if k.contains("multi_modal_projector.linear_1.bias") || k.contains("multi_modal_projector.0.bias") {
                normalized.insert("projector.0.bias".to_string(), v);
            } else if k.contains("multi_modal_projector.linear_2.weight") || k.contains("multi_modal_projector.2.weight") {
                normalized.insert("projector.2.weight".to_string(), v);
            } else if k.contains("multi_modal_projector.linear_2.bias") || k.contains("multi_modal_projector.2.bias") {
                normalized.insert("projector.2.bias".to_string(), v);
            } else if k.contains("encoder.layers.") {
                // Find layer index
                let parts: Vec<&str> = k.split('.').collect();
                if let Some(idx_str) = parts.iter().position(|&p| p == "layers").and_then(|pos| parts.get(pos + 1)) {
                    if let Ok(layer_idx) = idx_str.parse::<usize>() {
                        if k.contains("layer_norm1.weight") {
                            normalized.insert(format!("vision.layers.{}.ln1.weight", layer_idx), v);
                        } else if k.contains("layer_norm1.bias") {
                            normalized.insert(format!("vision.layers.{}.ln1.bias", layer_idx), v);
                        } else if k.contains("layer_norm2.weight") {
                            normalized.insert(format!("vision.layers.{}.ln2.weight", layer_idx), v);
                        } else if k.contains("layer_norm2.bias") {
                            normalized.insert(format!("vision.layers.{}.ln2.bias", layer_idx), v);
                        } else if k.contains("self_attn.out_proj.weight") || k.contains("self_attn.dense.weight") {
                            normalized.insert(format!("vision.layers.{}.attn_out.weight", layer_idx), v);
                        } else if k.contains("self_attn.out_proj.bias") || k.contains("self_attn.dense.bias") {
                            normalized.insert(format!("vision.layers.{}.attn_out.bias", layer_idx), v);
                        } else if k.contains("mlp.fc1.weight") || k.contains("mlp.dense_h_to_4h.weight") {
                            normalized.insert(format!("vision.layers.{}.ffn_up.weight", layer_idx), v);
                        } else if k.contains("mlp.fc1.bias") || k.contains("mlp.dense_h_to_4h.bias") {
                            normalized.insert(format!("vision.layers.{}.ffn_up.bias", layer_idx), v);
                        } else if k.contains("mlp.fc2.weight") || k.contains("mlp.dense_4h_to_h.weight") {
                            normalized.insert(format!("vision.layers.{}.ffn_down.weight", layer_idx), v);
                        } else if k.contains("mlp.fc2.bias") || k.contains("mlp.dense_4h_to_h.bias") {
                            normalized.insert(format!("vision.layers.{}.ffn_down.bias", layer_idx), v);
                        } else if k.contains("self_attn.q_proj.weight") {
                            q_weights.insert(layer_idx, v);
                        } else if k.contains("self_attn.k_proj.weight") {
                            k_weights.insert(layer_idx, v);
                        } else if k.contains("self_attn.v_proj.weight") {
                            v_weights.insert(layer_idx, v);
                        } else if k.contains("self_attn.q_proj.bias") {
                            q_biases.insert(layer_idx, v);
                        } else if k.contains("self_attn.k_proj.bias") {
                            k_biases.insert(layer_idx, v);
                        } else if k.contains("self_attn.v_proj.bias") {
                            v_biases.insert(layer_idx, v);
                        }
                    }
                }
            }
        }

        // Insert grouped projections back for processing
        for (layer_idx, v) in q_weights {
            normalized.insert(format!("vision.layers.{}.attn_q.weight", layer_idx), v);
        }
        for (layer_idx, v) in k_weights {
            normalized.insert(format!("vision.layers.{}.attn_k.weight", layer_idx), v);
        }
        for (layer_idx, v) in v_weights {
            normalized.insert(format!("vision.layers.{}.attn_v.weight", layer_idx), v);
        }
        for (layer_idx, v) in q_biases {
            normalized.insert(format!("vision.layers.{}.attn_q.bias", layer_idx), v);
        }
        for (layer_idx, v) in k_biases {
            normalized.insert(format!("vision.layers.{}.attn_k.bias", layer_idx), v);
        }
        for (layer_idx, v) in v_biases {
            normalized.insert(format!("vision.layers.{}.attn_v.bias", layer_idx), v);
        }
    }

    // Q/K/V weights are deliberately NOT merged into one fused `attn_qkv.weight`
    // here (separate `attn_q.weight`/`attn_k.weight`/`attn_v.weight` entries
    // are left in `normalized` as-is - both branches above already produce
    // them under these exact names). Merging requires knowing which axis is
    // "output" for THIS file's convention, which is ambiguous for a SQUARE
    // weight (every Q/K/V weight checked so far is square: embed_dim ==
    // embed_dim) from shape alone - this function has no access to the
    // known `hidden_dim` needed to disambiguate (see `linear`'s and
    // `VisionEncoder::load`'s own doc comments on why `ffn_up.weight`,
    // compared against `hidden_dim`, is what resolves this). A real,
    // confirmed bug used to live here: concatenating along a hardcoded
    // dim 1 is only correct for the `[in,out]` convention - for a file using
    // `[out,in]` (confirmed real: this exact codebase's own `linear()` doc
    // comment already documented a BF16 Gemma-4-E2B mmproj export using
    // `[out,in]`), it silently produced a `[out, 3*in]` garbage tensor
    // instead of the correct `[3*out, in]`. `VisionEncoder::load` now does
    // this merge itself, once orientation is actually known.
    //
    // Biases ARE merged here unconditionally: a 1D bias vector has no
    // orientation to get wrong, so simple concatenation along its only axis
    // is correct regardless of the weight convention.
    let mut q_biases = HashMap::new();
    let mut k_biases = HashMap::new();
    let mut v_biases = HashMap::new();
    let keys: Vec<String> = normalized.keys().cloned().collect();
    for k in keys {
        if k.starts_with("vision.layers.") {
            let parts: Vec<&str> = k.split('.').collect();
            if parts.len() >= 5 {
                if let Ok(layer_idx) = parts[2].parse::<usize>() {
                    let component = parts[3];
                    let param = parts[4];
                    if component == "attn_q" && param == "bias" {
                        if let Some(v) = normalized.remove(&k) {
                            q_biases.insert(layer_idx, v);
                        }
                    } else if component == "attn_k" && param == "bias" {
                        if let Some(v) = normalized.remove(&k) {
                            k_biases.insert(layer_idx, v);
                        }
                    } else if component == "attn_v" && param == "bias" {
                        if let Some(v) = normalized.remove(&k) {
                            v_biases.insert(layer_idx, v);
                        }
                    }
                }
            }
        }
    }
    for layer_idx in 0..num_layers {
        let q_b = q_biases.remove(&layer_idx);
        let k_b = k_biases.remove(&layer_idx);
        let v_b = v_biases.remove(&layer_idx);
        if let (Some(q_b), Some(k_b), Some(v_b)) = (q_b, k_b, v_b) {
            let qkv_b = Tensor::cat(&[&q_b, &k_b, &v_b], 0)?;
            normalized.insert(format!("vision.layers.{}.attn_qkv.bias", layer_idx), qkv_b);
        }
        // A missing bias is handled generically once the fused weight's real
        // shape is known - see `VisionEncoder::load`'s own merge step.
    }

    Ok(normalized)
}

pub fn load_image(path: &Path, image_size: usize, device: &Device) -> Result<Tensor> {
    let src = crate::types::MediaSource::Path(path.to_path_buf());
    load_image_with_norm(&src, image_size, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], device)
}

pub fn load_image_with_norm(
    source: &crate::types::MediaSource,
    image_size: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    device: &Device,
) -> Result<Tensor> {
    tracing::info!(
        "Loading image from {} resized to {} (mean={:?}, std={:?})",
        source.describe(), image_size, image_mean, image_std
    );

    let decoded = match source {
        crate::types::MediaSource::Path(p) => image::ImageReader::open(p)?
            .with_guessed_format()?
            .decode(),
        crate::types::MediaSource::Bytes(b) => image::ImageReader::new(std::io::Cursor::new(&b[..]))
            .with_guessed_format()?
            .decode(),
    };
    let img = decoded
        .with_context(|| format!("Failed to decode image {}", source.describe()))?
        .resize_exact(image_size as u32, image_size as u32, image::imageops::FilterType::Triangle);

    let rgb = img.to_rgb8();
    let mut data = vec![0.0f32; 3 * image_size * image_size];
    let safe_std = [
        if image_std[0].abs() > 1e-12 { image_std[0] } else { 1.0 },
        if image_std[1].abs() > 1e-12 { image_std[1] } else { 1.0 },
        if image_std[2].abs() > 1e-12 { image_std[2] } else { 1.0 },
    ];

    for y in 0..image_size {
        for x in 0..image_size {
            let pixel = rgb.get_pixel(x as u32, y as u32);
            let plane = image_size * image_size;
            data[y * image_size + x] = ((pixel[0] as f32 / 255.0) - image_mean[0]) / safe_std[0];
            data[plane + y * image_size + x] = ((pixel[1] as f32 / 255.0) - image_mean[1]) / safe_std[1];
            data[2 * plane + y * image_size + x] = ((pixel[2] as f32 / 255.0) - image_mean[2]) / safe_std[2];
        }
    }

    let t = Tensor::from_vec(data, (1, 3, image_size, image_size), device)?;
    Ok(t)
}

fn matmul_3d_2d(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    Ok(lhs.contiguous()?.matmul(&rhs.unsqueeze(0)?.contiguous()?)?)
}

/// `x @ weight`, auto-detecting whether `weight` is stored `[out, in]`
/// (standard PyTorch/HF convention — needs transposing first) or already
/// `[in, out]`, by comparing each axis against `x`'s actual feature
/// dimension. Confirmed empirically that this orientation is NOT a fixed
/// property of this GGUF-loading code path: a Q8_0 Qwen2-VL-2B mmproj
/// export loads its per-layer weights as `[in, out]`, while a BF16
/// Gemma-4-E2B mmproj export (different tool/file, same tensor-name
/// scheme) loads the *same conceptual* weights as `[out, in]` — almost
/// certainly a byproduct of each file's own quantization/export tooling,
/// not something this code controls. Guessing one fixed convention breaks
/// one file or the other; detecting per-tensor from its actual shape
/// works for both, and for any other GGUF export regardless of which
/// convention it happens to use.
/// `transpose_square_weights`: when `weight` is SQUARE (`dims[0]==dims[1]`),
/// shape alone can never disambiguate orientation (both axes trivially
/// match `in_dim`) - a real, confirmed bug fixed by resolving this ONCE per
/// file from an unambiguous reference weight instead (see
/// `VisionEncoder::load`'s own doc comment for how and why).
fn linear(x: &Tensor, weight: &Tensor, transpose_square_weights: bool) -> Result<Tensor> {
    let in_dim = x.dim(x.rank() - 1)?;
    let dims = weight.dims();
    if dims.len() != 2 {
        anyhow::bail!("linear: expected a 2D weight tensor, got shape {:?}", dims);
    }
    if dims[0] == dims[1] {
        if dims[0] != in_dim {
            anyhow::bail!(
                "linear: square weight shape {:?} does not match input feature dim {} on \
                 either axis - this tensor doesn't belong with this input at all (a real \
                 shape mismatch, not an orientation ambiguity)",
                dims, in_dim
            );
        }
        return if transpose_square_weights {
            matmul_3d_2d(x, &weight.t()?)
        } else {
            matmul_3d_2d(x, weight)
        };
    }
    if dims[1] == in_dim {
        // [out, in] - standard orientation, transpose before matmul.
        matmul_3d_2d(x, &weight.t()?)
    } else if dims[0] == in_dim {
        // [in, out] - already in the orientation matmul_3d_2d expects.
        matmul_3d_2d(x, weight)
    } else {
        anyhow::bail!(
            "linear: weight shape {:?} matches neither axis against input feature dim {} \
             - cannot determine [in,out] vs [out,in] orientation for this tensor",
            dims, in_dim
        )
    }
}

/// Add `bias` to the last dimension of `x`, but only if its length actually
/// matches — some real-world GGUF mmproj exports carry a bias tensor whose
/// shape doesn't match its own weight's output dimension (confirmed against
/// a real Qwen2-VL-2B-Instruct mmproj file: `ffn_up.bias` is `[1280]` while
/// `ffn_up.weight`'s output dimension is `5120`, an internally-inconsistent
/// export). Rather than crash on `broadcast_add`'s shape mismatch, skip a
/// bias that doesn't fit — matching CLAUDE.md's "no panic on malformed
/// external input" rule — and log it once so the gap is visible, not silent.
fn add_bias_if_matching(x: Tensor, bias: Option<&Tensor>, what: &str) -> Result<Tensor> {
    let Some(bias) = bias else { return Ok(x) };
    let expected = x.dim(x.rank() - 1)?;
    let actual = bias.dim(bias.rank() - 1)?;
    if actual != expected {
        tracing::warn!(
            "{what}: bias shape {:?} doesn't match expected output dim {} \
             (got {}) — this GGUF file's bias tensor appears inconsistent \
             with its own weight; skipping this bias rather than guessing",
            bias.dims(), expected, actual
        );
        return Ok(x);
    }
    Ok(x.broadcast_add(bias)?)
}

