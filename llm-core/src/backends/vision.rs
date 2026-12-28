use std::path::Path;
use std::collections::HashMap;
use anyhow::{Result, anyhow, Context};
use candle_core::{Tensor, Device, DType};

use llm_kernel::fused_elementwise::GateAct;
use llm_kernel::fused_step::{add_bias, clip};

use crate::types::ImageSizing;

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
    fn gate(self) -> GateAct {
        match self {
            VisionAct::Gelu => GateAct::GeluTanh,
            VisionAct::GeluQuick => GateAct::GeluQuick,
            VisionAct::Silu => GateAct::Silu,
        }
    }

    fn apply(self, x: &Tensor) -> Result<Tensor> {
        Ok(match self {
            VisionAct::Gelu => x.gelu()?,
            VisionAct::GeluQuick => (x * candle_nn::ops::sigmoid(&(x * 1.702)?)?)?,
            VisionAct::Silu => x.silu()?,
        })
    }
}

/// How a tower with 2-D rotary positions rotates a head's dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
enum VitRope {
    /// Qwen-VL: (row, column) angles, one rotation over the whole head.
    Joint { theta: f32 },
    /// Gemma-4: the first half of the head turns with the column, the second
    /// with the row, each half rotated on its own.
    PerAxis { theta: f32 },
}

impl VitRope {
    /// `(cos, sin)` as `[h * w, head_dim]`.
    fn tables(self, h: usize, w: usize, head_dim: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let (half, quarter) = (head_dim / 2, head_dim / 4);
        let (VitRope::Joint { theta } | VitRope::PerAxis { theta }) = self;
        let freq: Vec<f32> = (0..quarter).map(|k| theta.powf(-((2 * k) as f32) / half as f32)).collect();
        let mut angles = Vec::with_capacity(h * w * head_dim);
        for row in 0..h {
            for col in 0..w {
                let axes = match self {
                    VitRope::Joint { .. } => [row, col, row, col],
                    VitRope::PerAxis { .. } => [col, col, row, row],
                };
                angles.extend(axes.iter().flat_map(|&p| freq.iter().map(move |f| p as f32 * f)));
            }
        }
        let a = Tensor::from_vec(angles, (h * w, head_dim), device)?;
        Ok((a.cos()?, a.sin()?))
    }

    /// Rotates `t` (`[patches, heads, head_dim]`).
    fn apply(self, t: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
        let parts = match self {
            VitRope::Joint { .. } => 1,
            VitRope::PerAxis { .. } => 2,
        };
        llm_kernel::fused_step::rotate(t, cos, sin, parts)
    }
}

/// Fewest and most embeddings Gemma-4's processor makes of one image by default.
const POOLED_IMAGE_TOKENS: (usize, usize) = (70, 280);

/// Fewest and most embeddings of an image where the checkpoint sets no limits.
/// Attention cost grows with the square of the most.
const NATIVE_IMAGE_TOKENS: (usize, usize) = (8, 46 * 46);

/// Upper limit set by the operator (`LLM_IMAGE_MAX_TOKENS`).
fn image_token_cap() -> Result<Option<usize>> {
    match std::env::var("LLM_IMAGE_MAX_TOKENS") {
        Ok(v) => match v.parse() {
            Ok(n) if n > 0 => Ok(Some(n)),
            _ => Err(anyhow!("LLM_IMAGE_MAX_TOKENS={v}: expected a positive number")),
        },
        Err(_) => Ok(None),
    }
}

/// Resamples a square table of learned positions (`[side * side, c]`) to an
/// `h x w` grid: bilinear, corners on corners.
fn resample_positions(table: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let (n, c) = table.dims2()?;
    let side = n.isqrt();
    if side * side != n {
        anyhow::bail!("a table of {n} positions is not square");
    }
    if (h, w) == (side, side) {
        return Ok(table.clone());
    }
    // For every output line: the line before it, the one after, and how far
    // it lies between them.
    let axis = |len: usize| -> Vec<(usize, usize, f32)> {
        let step = if len > 1 { (side - 1) as f64 / (len - 1) as f64 } else { 0.0 };
        (0..len)
            .map(|i| {
                let at = i as f64 * step;
                let lo = (at.floor() as usize).min(side - 1);
                (lo, (lo + 1).min(side - 1), (at - lo as f64) as f32)
            })
            .collect()
    };
    let (rows, cols) = (axis(h), axis(w));
    let t = table.to_dtype(DType::F32)?;
    let mut sum = Tensor::zeros((h * w, c), DType::F32, table.device())?;
    for (low, right) in [(false, false), (false, true), (true, false), (true, true)] {
        let (mut index, mut weight) = (Vec::with_capacity(h * w), Vec::with_capacity(h * w));
        for &(r0, r1, fr) in &rows {
            for &(c0, c1, fc) in &cols {
                let (r, wr) = if low { (r1, fr) } else { (r0, 1.0 - fr) };
                let (c, wc) = if right { (c1, fc) } else { (c0, 1.0 - fc) };
                index.push((r * side + c) as u32);
                weight.push(wr * wc);
            }
        }
        let index = Tensor::from_vec(index, h * w, table.device())?;
        let weight = Tensor::from_vec(weight, (h * w, 1), table.device())?;
        sum = (sum + t.index_select(&index, 0)?.broadcast_mul(&weight)?)?;
    }
    Ok(sum.to_dtype(table.dtype())?)
}

pub struct VisionEncoder {
    weights: HashMap<String, Tensor>,
    /// Activation limits of clipped linear layers by weight name without
    /// `.weight`: input min, input max, output min, output max.
    clamps: HashMap<String, [f32; 4]>,
    rope: Option<VitRope>,
    /// Side of the patch square averaged into one embedding (1: no pooling).
    pool: usize,
    /// Side images are scaled to where `native` is `None`.
    pub image_size: usize,
    /// Set when the tower takes images of any shape.
    pub native: Option<ImageSizing>,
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
    let weight = weight.to_dtype(x.dtype())?.flatten_all()?.contiguous()?;
    Ok(candle_nn::ops::rms_norm(&x.contiguous()?, &weight, eps as f32)?)
}

fn rms_norm_no_scale(x: &Tensor, eps: f64) -> Result<Tensor> {
    let ones = Tensor::ones(x.dim(candle_core::D::Minus1)?, x.dtype(), x.device())?;
    rms_norm(x, &ones, eps)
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

/// No image is limited to so few pixels (90 x 90), nor has such an edge.
const LONGEST_EDGE: usize = 8192;

/// Fewest and most pixels of an image in an image processor's configuration.
/// Towers with native sizes store pixel counts under `shortest_edge` and
/// `longest_edge`; others mean the edge, told apart by its size.
fn pixel_limits(cfg: &serde_json::Value) -> (Option<usize>, Option<usize>) {
    let number = |v: &serde_json::Value| v.as_u64().and_then(|v| usize::try_from(v).ok());
    let edge = |name: &str| cfg.get("size").and_then(|s| s.get(name)).and_then(number);
    let (short, long) = (edge("shortest_edge"), edge("longest_edge"));
    let is_edge = long.or(short).is_some_and(|v| v <= LONGEST_EDGE);
    let area = |v: usize| if is_edge { v * v } else { v };
    let direct = |name: &str| cfg.get(name).and_then(number);
    (direct("min_pixels").or(short.map(area)), direct("max_pixels").or(long.map(area)))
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
                clamps: HashMap::new(),
                rope: None,
                pool: 1,
                image_size,
                native: None,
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
        let mut image_mean = None;
        let mut image_std = None;
        let mut ffn_act = VisionAct::Gelu;
        let mut has_gguf_norm = false;
        let mut feature_layers: Option<Vec<usize>> = None;
        let mut clamps: HashMap<String, [f32; 4]> = HashMap::new();
        let mut pool_factor = 3;
        // Pixel limits for one image, where the checkpoint declares them.
        let (mut min_pixels, mut max_pixels) = (None, None);

        let is_gguf = path.is_file() && path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.to_lowercase() == "gguf").unwrap_or(false);

        if is_gguf {
            let map = crate::loader::gguf_map::GgufMap::open(path)?;
            let model = &map.content;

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

            if let Some(v) = get_metadata_u32("clip.vision.projector.scale_factor") { pool_factor = (v as usize).max(1); }

            min_pixels = get_metadata_u32("clip.vision.image_min_pixels").map(|v| v as usize);
            max_pixels = get_metadata_u32("clip.vision.image_max_pixels").map(|v| v as usize);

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
                image_mean = Some(m);
                has_gguf_norm = true;
            }
            if let Some(s) = get_metadata_f32_3("clip.vision.image_std") {
                image_std = Some(s);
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
            let mut names = Vec::new();
            for name in model.tensor_infos.keys() {
                // Only load vision/projector tensors (`v.*` and `mm.*`) from combined
                // multimodal mmproj GGUF files — skipping `a.*` audio tensors avoids
                // duplicating ~500 MB+ of audio weights inside VisionEncoder VRAM.
                if !name.starts_with("v.") && !name.starts_with("mm.") || name.starts_with("mm.a.") {
                    continue;
                }
                // Limits of a clipped linear layer: part of the forward pass.
                if let Some(slot) = clamp_slot(name) {
                    set_clamp(&mut clamps, slot, &map.tensor(name, &cpu)?.dequantize(&cpu)?, name)?;
                    continue;
                }
                names.push(name);
            }
            let host = crate::loader::gguf_map::map_parallel(names.len(), |i| {
                Ok(map.tensor(names[i], &cpu)?.dequantize(&cpu)?.to_dtype(vision_dtype)?)
            })?;
            for (name, t) in names.into_iter().zip(host) {
                raw_weights.insert(name.clone(), t.to_device(device)?);
            }
        } else {
            // Load from Safetensors onto CPU first, then upload ONLY vision/projector
            // tensors to `device` so we never duplicate the entire LLM in GPU VRAM.
            let is_vision_key = |k: &str| {
                k.contains("vision")
                    || k.contains("visual")
                    || k.contains("patch_embedding")
                    || k.contains("position_embedding")
                    || k.contains("multi_modal_projector")
            };
            let files = crate::loader::safetensors::files(path)?;
            let map = crate::loader::st_map::SafetensorsMap::open(&files, is_vision_key)?;
            let mut names: Vec<(&String, String)> = Vec::new();
            for name in map.names() {
                let ours = gemma4_to_gguf_name(name).unwrap_or_else(|| name.clone());
                match clamp_slot(&ours) {
                    Some(slot) => set_clamp(&mut clamps, slot, &map.tensor(name)?, name)?,
                    None => names.push((name, ours)),
                }
            }
            names.sort_unstable();

            let vision_dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };
            crate::loader::gguf_map::map_in_order(
                names.len(),
                2 * crate::loader::gguf_map::load_threads(),
                |i| Ok(map.tensor(names[i].0)?.to_dtype(vision_dtype)?),
                |i, t| {
                    raw_weights.insert(names[i].1.clone(), t.to_device(device)?);
                    Ok(())
                },
            )?;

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
                    let meta = crate::model::config::parse_config(conf_path)
                        .with_context(|| format!("reading the vision tower's sizes from {}", conf_path.display()))?;
                    image_size = meta.vision_image_size.unwrap_or(image_size);
                    patch_size = meta.vision_patch_size.unwrap_or(patch_size);
                    hidden_dim = meta.vision_hidden_dim.unwrap_or(hidden_dim);
                    num_layers = meta.vision_num_layers.unwrap_or(num_layers);
                    num_heads = meta.vision_num_heads.unwrap_or(num_heads);
                    projection_dim = meta.vision_projection_dim.unwrap_or(projection_dim);
                    spatial_merge_size = meta.spatial_merge_size.unwrap_or(spatial_merge_size);
                    is_deepstack_layers = meta.is_deepstack_layers.unwrap_or_else(|| vec![false; num_layers]);
                    pool_factor = pooling_kernel(conf_path).unwrap_or(pool_factor);
                    ffn_act = match vision_hidden_act(conf_path).as_deref() {
                        Some("silu") => VisionAct::Silu,
                        Some("quick_gelu") => VisionAct::GeluQuick,
                        _ => ffn_act,
                    };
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
                    if let Some(m) = parse_f32_3("image_mean") { image_mean = Some(m); }
                    if let Some(s) = parse_f32_3("image_std") { image_std = Some(s); }
                }
                if !is_gguf {
                    (min_pixels, max_pixels) = pixel_limits(cfg);
                    if let Some(sz) = cfg.get("size") {
                        let parsed = sz.as_u64()
                            .or_else(|| sz.get("height").and_then(|v| v.as_u64()))
                            .or_else(|| sz.get("shortest_edge").and_then(|v| v.as_u64()))
                            .or_else(|| sz.get("longest_edge").and_then(|v| v.as_u64()));
                        // Of some models these are areas in pixels, not edges.
                        if let Some(v) = parsed.and_then(|v| usize::try_from(v).ok()).filter(|v| (1..=LONGEST_EDGE).contains(v)) { image_size = v; }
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

        let mut raw_weights = qwen_tower_to_gguf_names(raw_weights, &is_deepstack_layers)?;
        // A patch embedding stored as a linear layer takes a patch's pixels row
        // by row, colours last; as a convolution, colours come first.
        if let Some(w) = raw_weights.get("v.patch_embd.weight").filter(|w| w.rank() == 2) {
            let kernel = w.reshape((w.dim(0)?, patch_size, patch_size, 3))?.permute((0, 3, 1, 2))?.contiguous()?;
            raw_weights.insert("v.patch_embd.weight".to_string(), kernel);
        }

        // A second patch kernel is the other half of a temporal convolution
        // over two frames (Qwen-VL). A still image is the same frame twice,
        // so the kernels add up. These towers also use rotary positions,
        // with or without a learned position table.
        let temporal = match (raw_weights.remove("v.patch_embd.weight.1"), raw_weights.get("v.patch_embd.weight")) {
            (Some(second), Some(first)) => {
                let sum = (first + second)?;
                raw_weights.insert("v.patch_embd.weight".to_string(), sum);
                true
            }
            _ => false,
        };

        let (mut weights, mut unused) = normalize_vision_tensors(raw_weights, num_layers, device)?;
        unused.extend(weights.keys().filter(|k| !encoder_uses(k)).cloned());
        if !unused.is_empty() {
            unused.sort_unstable();
            anyhow::bail!(
                "this vision tower is not supported: the encoder has no use for {} of its tensors ({}{}), \
                 and without them its picture features would be wrong",
                unused.len(),
                unused[..unused.len().min(4)].join(", "),
                if unused.len() > 4 { ", ..." } else { "" }
            );
        }

        // Positions stored as one table per axis mark Gemma-4's tower: it also
        // rotates per axis, takes pixels in [-1, 1] and averages patch squares.
        let pos = weights.get("vision.pos_embed.weight");
        let per_axis_table = pos.is_some_and(|p| p.rank() == 3 && p.dims()[0] == 2);
        let head_dim = hidden_dim / num_heads.max(1);
        let rope = if head_dim < 4 || !head_dim.is_multiple_of(4) || num_layers == 0 {
            None
        } else if per_axis_table {
            Some(VitRope::PerAxis { theta: 100.0 })
        } else if temporal || pos.is_none() {
            Some(VitRope::Joint { theta: 10000.0 })
        } else {
            None
        };
        let pool = if per_axis_table && num_layers > 0 { pool_factor } else { 1 };
        // Rotary and per-axis positions reach any grid, and a square table can
        // be resampled next to them.
        let any_grid = rope.is_some()
            && pos.is_none_or(|p| per_axis_table || p.dims2().is_ok_and(|(n, _)| n.isqrt() * n.isqrt() == n));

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

        let native = if any_grid {
            let align = patch_size * if pool > 1 { pool } else { spatial_merge_size.max(1) };
            let (fewest, most) = if pool > 1 { POOLED_IMAGE_TOKENS } else { NATIVE_IMAGE_TOKENS };
            let tokens = |pixels: usize| pixels / (align * align);
            let most = image_token_cap()?.unwrap_or_else(|| max_pixels.map_or(most, |p| tokens(p).min(most))).max(1);
            let fewest = min_pixels.map_or(fewest, tokens).clamp(1, most);
            Some(ImageSizing::Native { align, min_tokens: fewest, max_tokens: most })
        } else {
            None
        };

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
        for layer_idx in 0..num_layers {
            let q_key = format!("vision.layers.{}.attn_q.weight", layer_idx);
            let k_key = format!("vision.layers.{}.attn_k.weight", layer_idx);
            let v_key = format!("vision.layers.{}.attn_v.weight", layer_idx);
            // One projection can stand in for the three only where their
            // inputs are limited alike; each keeps its own output limits.
            let limits = |n: &str| clamps.get(&format!("vision.layers.{layer_idx}.attn_{n}")).map(|c| [c[0], c[1]]);
            if limits("q") != limits("k") || limits("q") != limits("v") {
                continue;
            }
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
            }
        }

        Ok(Self {
            weights,
            clamps,
            rope,
            pool,
            image_size,
            native,
            patch_size,
            hidden_dim,
            num_layers,
            num_heads,
            projection_dim,
            spatial_merge_size,
            is_deepstack_layers,
            // `encode` maps [0, 1] to [-1, 1] itself for a pooled tower
            // whose checkpoint asks for no normalization.
            image_mean: image_mean.unwrap_or(if pool > 1 { [0.0; 3] } else { [0.5; 3] }),
            image_std: image_std.unwrap_or(if pool > 1 { [1.0; 3] } else { [0.5; 3] }),
            transpose_square_weights,
            feature_layers,
            ffn_act,
            ir_graph: None,
        })
    }

    /// `x @ weight` for the layer named `key`, within its activation limits.
    fn lin(&self, x: &Tensor, weight: &Tensor, key: &str) -> Result<Tensor> {
        let Some([in_min, in_max, out_min, out_max]) = self.clamps.get(key) else {
            return linear(x, weight, self.transpose_square_weights);
        };
        let y = linear(&clip(x, (*in_min, *in_max))?, weight, self.transpose_square_weights)?;
        clip(&y, (*out_min, *out_max))
    }

    /// The fused Q/K/V projection of block `i`: bias, split and each part's
    /// output limits in one pass over the product.
    fn project_qkv(&self, x: &Tensor, weight: &Tensor, i: usize) -> Result<Vec<Tensor>> {
        let limits: Vec<[f32; 4]> =
            ["q", "k", "v"].iter().filter_map(|n| self.clamps.get(&format!("vision.layers.{i}.attn_{n}")).copied()).collect();
        let qkv = match limits.first() {
            Some(l) => linear(&clip(x, (l[0], l[1]))?, weight, self.transpose_square_weights)?,
            None => linear(x, weight, self.transpose_square_weights)?,
        };
        let n = qkv.dim(2)?;
        let bias = self.weights.get(&format!("vision.layers.{i}.attn_qkv.bias"));
        let bias = bias.map(|b| b.to_dtype(qkv.dtype())?.flatten_all()).transpose()?;
        let out: Vec<(f32, f32)> = limits.iter().map(|l| (l[2], l[3])).collect();
        llm_kernel::fused_step::split_clip(&qkv.reshape(((), n))?, bias.as_ref(), &[n / 3; 3], &out)
    }

    /// Averages every `pool x pool` square of the `h x w` patch grid and
    /// applies the tower's output scale (`[1, h * w, c]` in and out).
    fn pool_patches(&self, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let (k, c) = (self.pool, x.dim(2)?);
        let (gh, gw) = (h / k, w / k);
        if gh * k != h || gw * k != w {
            anyhow::bail!("vision pooling: a {h}x{w} patch grid is not a multiple of {k}");
        }
        let x = x.to_dtype(DType::F32)?.reshape(&[gh, k, gw, k, c][..])?.mean((1, 3))?;
        let x = (x.reshape((1, gh * gw, c))? * (c as f64).sqrt())?;
        match (self.weights.get("vision.std_bias"), self.weights.get("vision.std_scale")) {
            (Some(b), Some(s)) => {
                Ok(x.broadcast_sub(&b.to_dtype(DType::F32)?)?.broadcast_mul(&s.to_dtype(DType::F32)?)?)
            }
            _ => Ok(x),
        }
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

        let rescaled;
        // Pixels normalized with the checkpoint's own mean are in [-1, 1] already.
        let raw = self.image_mean == [0.0; 3] && self.image_std == [1.0; 3];
        let pixel_values = if self.pool > 1 && raw {
            rescaled = ((pixel_values * 2.0)? - 1.0)?;
            &rescaled
        } else {
            pixel_values
        };
        let mut x = pixel_values.conv2d(patch_emb_w, 0, self.patch_size, 1, 1)?;

        if let Some(bias) = patch_emb_b {
            let out_c = x.dim(1)?;
            if bias.elem_count() == out_c {
                let bias_reshaped = bias.reshape((1, out_c, 1, 1))?;
                x = x.broadcast_add(&bias_reshaped)?;
            } else {
                anyhow::bail!("the vision patch embedding has {out_c} channels but its bias has {}", bias.elem_count());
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
                // One table per axis, the column's first.
                let x_table = pos_emb.get(0)?.narrow(0, 0, w)?; // Shape [w, c]
                let y_table = pos_emb.get(1)?.narrow(0, 0, h)?; // Shape [h, c]
                let y_reshaped = y_table.reshape((h, 1, c))?;
                let x_reshaped = x_table.reshape((1, w, c))?;
                let grid_pos = y_reshaped.broadcast_add(&x_reshaped)?; // Shape [h, w, c]
                let pos_to_add = grid_pos.reshape((1, num_patches, c))?;
                x = x.broadcast_add(&pos_to_add)?;
            } else if pos_shape.dims().len() >= 2 && pos_shape.dim(pos_shape.rank() - 1).unwrap_or(0) == c {
                // 1D learned absolute position embedding table [N, hidden_dim]
                let resampled = if self.native.is_some() { resample_positions(pos_emb, h, w)? } else { pos_emb.clone() };
                let pos_emb = &resampled;
                let pos_len = pos_emb.dim(0)?;
                if pos_len != num_patches {
                    // One more is CLIP's class token, which comes first: every
                    // patch would get its neighbour's position.
                    anyhow::bail!("this vision tower is not supported: it has {pos_len} positions for the {num_patches} patches ({h}x{w}) of an image");
                }
                x = x.broadcast_add(&pos_emb.reshape((1, num_patches, c))?)?;
            } else {
                anyhow::bail!("this vision tower is not supported: its position table is {:?}, for patches of {c} values", pos_shape.dims());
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

        let rope = match self.rope {
            Some(r) => Some((r, r.tables(h, w, head_dim, x.device())?)),
            None => None,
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

            // Self attention: one fused projection, or three limited ones.
            let split = |t: &Tensor| t.reshape((num_patches, self.num_heads, head_dim));
            let [mut q, mut k, mut v] = if let Some(qkv_w) = self.weights.get(&format!("vision.layers.{i}.attn_qkv.weight")) {
                let p = self.project_qkv(&x_ln1, qkv_w, i)?;
                [split(&p[0])?, split(&p[1])?, split(&p[2])?]
            } else {
                let project = |name: &str| -> Result<Tensor> {
                    let key = format!("vision.layers.{i}.{name}");
                    let w = self.weights.get(&format!("{key}.weight")).ok_or_else(|| anyhow!("{key}.weight not found"))?;
                    Ok(split(&self.lin(&x_ln1, w, &key)?)?)
                };
                [project("attn_q")?, project("attn_k")?, project("attn_v")?]
            };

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

            if let Some((r, tables)) = &rope {
                q = r.apply(&q, tables)?;
                k = r.apply(&k, tables)?;
            }

            let attn_out = llm_kernel::flash_paged::full_attention(&q.unsqueeze(0)?, &k.unsqueeze(0)?, &v.unsqueeze(0)?, scale)?;
            let attn_out = attn_out.reshape((1, num_patches, self.hidden_dim))?;

            // Output projection
            let out_w = self.weights.get(&format!("vision.layers.{}.attn_out.weight", i))
                .ok_or_else(|| anyhow!("vision.layers.{}.attn_out.weight not found", i))?;
            let out_b = self.weights.get(&format!("vision.layers.{}.attn_out.bias", i));
            let mut attn_out_proj = self.lin(&attn_out, out_w, &format!("vision.layers.{i}.attn_out"))?.to_dtype(work_dtype)?;
            if let Some(bias) = out_b {
                attn_out_proj = add_bias(&attn_out_proj, &bias.to_dtype(work_dtype)?)?;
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
                let up = add_bias_if_matching(self.lin(&x_ln2, ffn_up_w, &format!("vision.layers.{i}.ffn_up"))?, ffn_up_b, "ffn_up")?;
                let gate = add_bias_if_matching(self.lin(&x_ln2, gate_w, &format!("vision.layers.{i}.ffn_gate"))?, ffn_gate_b, "ffn_gate")?;
                llm_kernel::fused_elementwise::gated_act(&gate, &up, self.ffn_act.gate())?
            } else {
                // Standard MLP
                let up = add_bias_if_matching(self.lin(&x_ln2, ffn_up_w, &format!("vision.layers.{i}.ffn_up"))?, ffn_up_b, "ffn_up")?;
                self.ffn_act.apply(&up)?
            };

            let mut mlp_out = add_bias_if_matching(
                self.lin(&mlp, ffn_down_w, &format!("vision.layers.{i}.ffn_down"))?.to_dtype(work_dtype)?,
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
                let merged = spatial_merge(&x, (h, w), self.spatial_merge_size)?;
                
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
        if self.pool > 1 {
            x = self.pool_patches(&x, h, w)?;
        }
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
        }
        .to_dtype(work_dtype)?;

        // Spatial Merge final output
        // A pooled tower has averaged its patches already.
        let merged = if self.pool > 1 { x_ln } else { spatial_merge(&x_ln, (h, w), self.spatial_merge_size)? };

        // Main Projector (supports both 1-layer and 2-layer MLP projectors)
        let mm_0_w = self.weights.get("projector.0.weight")
            .ok_or_else(|| anyhow!("projector.0.weight not found"))?;
        let mm_0_b = self.weights.get("projector.0.bias");
 
        let mut proj = self.lin(&merged, mm_0_w, "projector.0")?;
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

/// `v.blk.0.attn_q.input_min` -> (`vision.layers.0.attn_q`, 0): the layer a
/// limit belongs to, by our weight name, and its index in `clamps`.
fn clamp_slot(name: &str) -> Option<(String, usize)> {
    let (layer, limit) = name.rsplit_once('.')?;
    let slot = ["input_min", "input_max", "output_min", "output_max"].iter().position(|l| *l == limit)?;
    let base = match layer.strip_prefix("v.blk.") {
        Some(rest) => format!("vision.layers.{rest}"),
        None if layer == "mm.input_projection" => "projector.0".to_string(),
        None => layer.to_string(),
    };
    Some((base, slot))
}

fn set_clamp(clamps: &mut HashMap<String, [f32; 4]>, (base, slot): (String, usize), t: &Tensor, name: &str) -> Result<()> {
    let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let limit = *v.first().ok_or_else(|| anyhow!("{name} is empty"))?;
    clamps.entry(base).or_insert([f32::MIN, f32::MAX, f32::MIN, f32::MAX])[slot] = limit;
    Ok(())
}

/// GGUF name of a tensor of Gemma 4's vision tower, from its name in the
/// original files. `None` for any other tensor.
fn gemma4_to_gguf_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("model.").unwrap_or(name);
    match rest {
        "embed_vision.embedding_projection.weight" => return Some("mm.input_projection.weight".into()),
        "vision_tower.patch_embedder.input_proj.weight" => return Some("v.patch_embd.weight".into()),
        "vision_tower.patch_embedder.position_embedding_table" => return Some("v.position_embd.weight".into()),
        "vision_tower.std_bias" => return Some("v.std_bias".into()),
        "vision_tower.std_scale" => return Some("v.std_scale".into()),
        _ => {}
    }
    let (layer, rest) = rest.strip_prefix("vision_tower.encoder.layers.")?.split_once('.')?;
    let (part, param) = rest.rsplit_once('.')?;
    let part = match part.strip_suffix(".linear").unwrap_or(part) {
        "input_layernorm" => "ln1",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_out",
        "self_attn.q_norm" => "attn_q_norm",
        "self_attn.k_norm" => "attn_k_norm",
        "post_attention_layernorm" => "attn_post_norm",
        "pre_feedforward_layernorm" => "ln2",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        "post_feedforward_layernorm" => "ffn_post_norm",
        _ => return None,
    };
    Some(format!("v.blk.{layer}.{part}.{param}"))
}

/// Joins every `merge_size x merge_size` square of the `h x w` patch grid.
fn spatial_merge(x: &Tensor, (h, w): (usize, usize), merge_size: usize) -> Result<Tensor> {
    if merge_size <= 1 {
        return Ok(x.clone());
    }
    let (b, _, dim) = x.dims3()?;
    let (rows, cols) = (h / merge_size, w / merge_size);
    let x_reshaped = x.reshape((b, rows, merge_size, cols, merge_size, dim))?;
    let x_permuted = x_reshaped.permute((0, 1, 3, 2, 4, 5))?;
    let merged = x_permuted.reshape((b, rows * cols, merge_size * merge_size * dim))?;
    Ok(merged)
}

/// `vision_config.hidden_act` of an HF `config.json`.
fn vision_hidden_act(config: &Path) -> Option<String> {
    let root: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config).ok()?).ok()?;
    Some(root.get("vision_config")?.get("hidden_act")?.as_str()?.to_string())
}

/// `vision_config.pooling_kernel_size` of an HF `config.json`.
fn pooling_kernel(config: &Path) -> Option<usize> {
    let root: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config).ok()?).ok()?;
    let v = root.get("vision_config")?.get("pooling_kernel_size")?.as_u64()?;
    usize::try_from(v).ok().filter(|&v| v > 0)
}

/// HF Qwen-VL towers (`[model.]visual.blocks.N...`) under the names, and with
/// the split patch kernel, that their GGUF export has. Other tensors pass
/// through. A layer this naming does not cover keeps its name, so the encoder
/// reports it as missing instead of running without it.
fn qwen_tower_to_gguf_names(raw: HashMap<String, Tensor>, deepstack: &[bool]) -> Result<HashMap<String, Tensor>> {
    // The k-th deepstack merger belongs to the k-th marked block.
    let deepstack_blocks: Vec<usize> = (0..deepstack.len()).filter(|&i| deepstack[i]).collect();
    let mut out = HashMap::with_capacity(raw.len() + 1);
    for (name, t) in raw {
        let Some(rest) = name.strip_prefix("model.").unwrap_or(&name).strip_prefix("visual.") else {
            out.insert(name, t);
            continue;
        };
        if rest == "patch_embed.proj.weight" && t.rank() == 5 {
            // `[c, rgb, frames, h, w]`: one kernel per frame.
            let frames = t.dim(2)?;
            out.insert("v.patch_embd.weight".into(), t.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?);
            if frames > 1 {
                out.insert("v.patch_embd.weight.1".into(), t.narrow(2, 1, frames - 1)?.sum(2)?);
            }
            continue;
        }
        let renamed = gguf_tower_name(rest, &deepstack_blocks);
        out.insert(renamed.unwrap_or(name), t);
    }
    Ok(out)
}

/// GGUF name of a Qwen-VL tower tensor (its HF name after `visual.`).
fn gguf_tower_name(rest: &str, deepstack_blocks: &[usize]) -> Option<String> {
    let (layer, param) = rest.rsplit_once('.')?;
    let mlp = |l: &str| match l {
        "linear_fc1" | "fc1" => Some(1),
        "linear_fc2" | "fc2" => Some(2),
        _ => None,
    };
    let base = if let Some(l) = layer.strip_prefix("blocks.") {
        let (n, part) = l.split_once('.')?;
        let part = match part {
            "norm1" => "ln1",
            "norm2" => "ln2",
            "attn.qkv" => "attn_qkv",
            "attn.proj" => "attn_out",
            _ => match mlp(part.strip_prefix("mlp.")?)? {
                1 => "ffn_up",
                _ => "ffn_down",
            },
        };
        format!("v.blk.{n}.{part}")
    } else if let Some(l) = layer.strip_prefix("deepstack_merger_list.") {
        let (k, part) = l.split_once('.')?;
        let block = deepstack_blocks.get(k.parse::<usize>().ok()?)?;
        match mlp(part) {
            Some(i) => format!("v.deepstack.{block}.fc{i}"),
            None if part == "norm" => format!("v.deepstack.{block}.norm"),
            None => return None,
        }
    } else {
        match layer {
            "patch_embed.proj" => "v.patch_embd",
            "pos_embed" => "v.position_embd",
            "merger.norm" | "merger.ln_q" => "v.post_ln",
            "merger.linear_fc1" | "merger.mlp.0" => "mm.0",
            "merger.linear_fc2" | "merger.mlp.2" => "mm.2",
            _ => return None,
        }
        .to_string()
    };
    Some(format!("{base}.{param}"))
}

/// Whether [`VisionEncoder::encode`] computes with the tensor of this
/// (normalized) name. One it would ignore, such as CLIP's `pre_ln` or a layer
/// scale, belongs to a tower of another design.
fn encoder_uses(name: &str) -> bool {
    let layer_part = |rest: &str| rest.split_once('.').map(|(_, part)| part.to_string());
    if let Some(rest) = name.strip_prefix("vision.layers.") {
        let Some(part) = layer_part(rest) else { return false };
        let Some((component, param)) = part.rsplit_once('.') else { return false };
        return match component {
            "ln1" | "ln2" | "attn_qkv" | "attn_q" | "attn_k" | "attn_v" | "attn_out" | "ffn_up" | "ffn_down" | "ffn_gate" => {
                matches!(param, "weight" | "bias")
            }
            "attn_q_norm" | "attn_k_norm" | "attn_post_norm" | "ffn_post_norm" => param == "weight",
            _ => false,
        };
    }
    if let Some(rest) = name.strip_prefix("deepstack.") {
        return layer_part(rest)
            .is_some_and(|p| matches!(p.as_str(), "norm.weight" | "norm.bias" | "fc1.weight" | "fc1.bias" | "fc2.weight" | "fc2.bias"));
    }
    matches!(
        name,
        "vision.patch_embed.weight"
            | "vision.patch_embed.bias"
            | "vision.pos_embed.weight"
            | "vision.post_ln.weight"
            | "vision.post_ln.bias"
            | "vision.std_bias"
            | "vision.std_scale"
            | "projector.0.weight"
            | "projector.0.bias"
            | "projector.2.weight"
            | "projector.2.bias"
    )
}

fn normalize_vision_tensors(
    raw: HashMap<String, Tensor>,
    num_layers: usize,
    _device: &Device,
) -> Result<(HashMap<String, Tensor>, Vec<String>)> {
    let mut normalized = HashMap::new();
    let mut unused = Vec::new();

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
            } else if k == "v.std_bias" || k == "v.std_scale" {
                normalized.insert(k.replacen("v.", "vision.", 1), v);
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
                let norm_key = match k.split('.').collect::<Vec<_>>()[..] {
                    [_, _, layer, component, param] => {
                        layer.parse::<usize>().ok().map(|l| format!("vision.layers.{l}.{component}.{param}"))
                    }
                    _ => None,
                };
                match norm_key {
                    Some(name) => {
                        normalized.insert(name, v);
                    }
                    None => unused.push(k),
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
            } else if !k.starts_with("v.head.") {
                // `v.head`: SigLIP's pooling head makes one vector of the
                // whole picture; language models read the patches before it.
                unused.push(k);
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
                        } else {
                            unused.push(k);
                        }
                    }
                }
            } else if ["vision", "visual", "multi_modal_projector"].iter().any(|part| k.contains(part))
                && !["vision_model.head.", "position_ids", "inv_freq"].iter().any(|part| k.contains(part))
            {
                // (Not the pooling head, see above, nor buffers derived from
                // the shape. The name filter also lets some text tensors in.)
                unused.push(k);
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
        match (q_b, k_b, v_b) {
            (Some(q_b), Some(k_b), Some(v_b)) => {
                let qkv_b = Tensor::cat(&[&q_b, &k_b, &v_b], 0)?;
                normalized.insert(format!("vision.layers.{}.attn_qkv.bias", layer_idx), qkv_b);
            }
            (None, None, None) => {}
            _ => anyhow::bail!("vision block {layer_idx} has a bias on only some of its Q/K/V projections; this is not supported"),
        }
        // A missing bias is handled generically once the fused weight's real
        // shape is known - see `VisionEncoder::load`'s own merge step.
    }

    Ok((normalized, unused))
}

/// Decodes an image file; its format is read from the content.
pub fn decode_image(source: &crate::types::MediaSource) -> Result<image::DynamicImage> {
    let decoded = match source {
        crate::types::MediaSource::Path(p) => image::ImageReader::open(p)
            .with_context(|| format!("cannot open {}", p.display()))?
            .with_guessed_format()?
            .decode(),
        crate::types::MediaSource::Bytes(b) => {
            image::ImageReader::new(std::io::Cursor::new(&b[..])).with_guessed_format()?.decode()
        }
    };
    decoded.map_err(|e| anyhow!("image {} could not be decoded: {e}", source.describe()))
}

/// `img` scaled to `width x height` and normalized, as `[1, 3, height, width]`.
pub fn image_tensor(
    img: &image::DynamicImage,
    (width, height): (usize, usize),
    mean: [f32; 3],
    std: [f32; 3],
    device: &Device,
) -> Result<Tensor> {
    let rgb = if (img.width() as usize, img.height() as usize) == (width, height) {
        img.to_rgb8()
    } else {
        img.resize_exact(width as u32, height as u32, image::imageops::FilterType::CatmullRom).to_rgb8()
    };
    let plane = width * height;
    let mut data = vec![0.0f32; 3 * plane];
    for (c, out) in data.chunks_exact_mut(plane.max(1)).enumerate() {
        let std = if std[c].abs() > 1e-12 { std[c] } else { 1.0 };
        for (o, px) in out.iter_mut().zip(rgb.pixels()) {
            *o = (px[c] as f32 / 255.0 - mean[c]) / std;
        }
    }
    Ok(Tensor::from_vec(data, (1, 3, height, width), device)?)
}

fn matmul_3d_2d(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    let (b, n, k) = lhs.dims3()?;
    // A transposed weight is read as it lies, not copied into order first.
    Ok(lhs.reshape((b * n, k))?.matmul(rhs)?.reshape((b, n, ()))?)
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
        anyhow::bail!("vision tower: {what} makes {expected} values but its bias {:?} has {actual}", bias.dims());
    }
    add_bias(&x, bias)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_limits_are_pixels_or_edges() {
        let of = |v: serde_json::Value| super::pixel_limits(&v);
        let qwen = serde_json::json!({ "size": { "shortest_edge": 65536, "longest_edge": 16777216 } });
        assert_eq!(of(qwen), (Some(65536), Some(16777216)));
        let edges = serde_json::json!({ "size": { "shortest_edge": 384, "longest_edge": 768 } });
        assert_eq!(of(edges), (Some(384 * 384), Some(768 * 768)));
        let direct = serde_json::json!({ "min_pixels": 3136, "size": { "height": 224, "width": 224 } });
        assert_eq!(of(direct), (Some(3136), None));
    }
    use candle_core::IndexOp;

    #[test]
    fn rope_turns_each_patch_by_its_row_and_column() -> Result<()> {
        let dev = Device::Cpu;
        // Head of 4: one frequency (1.0) per axis, so angles are positions.
        let t = Tensor::ones((6, 1, 4), DType::F32, &dev)?;
        let at = |rope: VitRope, patch: usize| -> Result<Vec<f32>> {
            let out = rope.apply(&t, &rope.tables(2, 3, 4, &dev)?)?;
            Ok(out.i((patch, 0))?.to_vec1()?)
        };
        // Patch 5 of a 2x3 grid is row 1, column 2.
        let (r, c) = (1f32, 2f32);
        let joint = [r.cos() - r.sin(), c.cos() - c.sin(), r.cos() + r.sin(), c.cos() + c.sin()];
        let per_axis = [c.cos() - c.sin(), c.cos() + c.sin(), r.cos() - r.sin(), r.cos() + r.sin()];
        for (rope, want) in [(VitRope::Joint { theta: 1e4 }, joint), (VitRope::PerAxis { theta: 100.0 }, per_axis)] {
            for (g, w) in at(rope, 5)?.iter().zip(want) {
                assert!((g - w).abs() < 1e-5, "{g} vs {w}");
            }
            assert_eq!(at(rope, 0)?, [1.0; 4]);
        }
        Ok(())
    }

    #[test]
    fn positions_resample_between_the_corners() -> Result<()> {
        // A plane: the value at (row, column) of a 4x4 table is 10 row + column.
        let table: Vec<f32> = (0..16).map(|i| (10 * (i / 4) + i % 4) as f32).collect();
        let table = Tensor::from_vec(table, (16, 1), &Device::Cpu)?;
        let got = resample_positions(&table, 7, 3)?.flatten_all()?.to_vec1::<f32>()?;
        for (i, v) in got.iter().enumerate() {
            let want = 10.0 * (i / 3) as f32 * 0.5 + (i % 3) as f32 * 1.5;
            assert!((v - want).abs() < 1e-4, "{i}: {v} vs {want}");
        }
        assert_eq!(resample_positions(&table, 4, 4)?.to_vec2::<f32>()?, table.to_vec2::<f32>()?);
        assert_eq!(resample_positions(&table, 1, 1)?.to_vec2::<f32>()?, [[0.0]]);
        Ok(())
    }

    #[test]
    fn merging_joins_neighbours_of_a_wide_grid() -> Result<()> {
        // 2 rows, 6 columns: the first square is patches 0, 1, 6 and 7.
        let x = Tensor::arange(0f32, 12.0, &Device::Cpu)?.reshape((1, 12, 1))?;
        let got = spatial_merge(&x, (2, 6), 2)?.squeeze(0)?.to_vec2::<f32>()?;
        assert_eq!(got, [[0., 1., 6., 7.], [2., 3., 8., 9.], [4., 5., 10., 11.]]);
        Ok(())
    }

    #[test]
    fn clamp_tensors_map_to_their_layer() {
        assert_eq!(clamp_slot("v.blk.3.attn_q.input_max"), Some(("vision.layers.3.attn_q".into(), 1)));
        assert_eq!(clamp_slot("mm.input_projection.output_min"), Some(("projector.0".into(), 2)));
        assert_eq!(clamp_slot("v.blk.3.attn_q.weight"), None);
    }

    #[test]
    fn qwen_tower_names_map_to_the_gguf_export() -> Result<()> {
        for (hf, gguf) in [
            ("blocks.7.attn.qkv.bias", Some("v.blk.7.attn_qkv.bias")),
            ("blocks.7.mlp.linear_fc2.weight", Some("v.blk.7.ffn_down.weight")),
            ("merger.norm.weight", Some("v.post_ln.weight")),
            ("merger.mlp.2.weight", Some("mm.2.weight")),
            ("deepstack_merger_list.1.linear_fc1.weight", Some("v.deepstack.8.fc1.weight")),
            // A gated tower attends in windows, which this naming does not cover.
            ("blocks.7.mlp.gate_proj.weight", None),
        ] {
            assert_eq!(gguf_tower_name(hf, &[5, 8]).as_deref(), gguf, "{hf}");
        }
        let t = Tensor::arange(0f32, 24., &Device::Cpu)?.reshape((1, 3, 2, 2, 2))?;
        let raw = HashMap::from([("model.visual.patch_embed.proj.weight".to_string(), t), ("lm.x".to_string(), Tensor::zeros(1, DType::F32, &Device::Cpu)?)]);
        let out = qwen_tower_to_gguf_names(raw, &[])?;
        assert_eq!(out["v.patch_embd.weight.1"].flatten_all()?.to_vec1::<f32>()?[..4], [4., 5., 6., 7.]);
        assert_eq!(out["v.patch_embd.weight"].dims(), [1, 3, 2, 2]);
        assert!(out.contains_key("lm.x"));
        Ok(())
    }

    /// A one-block GGUF tower for 8x8 images in 4x4 patches, written with the
    /// given changes: a tensor to add, or to take out (`None`).
    fn tower(name: &str, changes: &[(&str, Option<&[usize]>)]) -> Result<std::path::PathBuf> {
        use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
        let mut shapes: std::collections::BTreeMap<&str, Vec<usize>> = [
            ("v.patch_embd.weight", vec![8, 3, 4, 4]),
            ("v.position_embd.weight", vec![4, 8]),
            ("v.blk.0.ln1.weight", vec![8]),
            ("v.blk.0.ln1.bias", vec![8]),
            ("v.blk.0.ln2.weight", vec![8]),
            ("v.blk.0.ln2.bias", vec![8]),
            ("v.blk.0.attn_q.weight", vec![8, 8]),
            ("v.blk.0.attn_k.weight", vec![8, 8]),
            ("v.blk.0.attn_v.weight", vec![8, 8]),
            ("v.blk.0.attn_out.weight", vec![8, 8]),
            ("v.blk.0.ffn_up.weight", vec![16, 8]),
            ("v.blk.0.ffn_down.weight", vec![8, 16]),
            ("v.head.probe", vec![8]),
            ("mm.0.weight", vec![6, 8]),
            ("mm.a.input_projection.weight", vec![6, 6]),
            ("a.blk.0.ln1.weight", vec![8]),
        ]
        .into();
        for (k, shape) in changes {
            match shape {
                Some(s) => shapes.insert(k, s.to_vec()),
                None => shapes.remove(k),
            };
        }
        let tensors = shapes
            .iter()
            .map(|(k, s)| Ok((*k, QTensor::quantize(&Tensor::ones(s.as_slice(), DType::F32, &Device::Cpu)?, GgmlDType::F32)?)))
            .collect::<Result<Vec<_>>>()?;
        let meta: Vec<(String, gguf_file::Value)> =
            [("image_size", 8), ("patch_size", 4), ("embedding_length", 8), ("block_count", 1), ("attention.head_count", 2)]
                .map(|(k, v)| (format!("clip.vision.{k}"), gguf_file::Value::U32(v)))
                .into();
        let path = std::env::temp_dir().join(format!("llm_vision_test_{name}_{}.gguf", std::process::id()));
        let mut f = std::fs::File::create(&path)?;
        gguf_file::write(&mut f, &meta.iter().map(|(k, v)| (k.as_str(), v)).collect::<Vec<_>>(), &tensors.iter().map(|(k, t)| (*k, t)).collect::<Vec<_>>())?;
        Ok(path)
    }

    /// Loads and runs that tower: embeddings per image.
    fn encode(name: &str, changes: &[(&str, Option<&[usize]>)]) -> Result<usize> {
        let path = tower(name, changes)?;
        let enc = VisionEncoder::load(&path, &Device::Cpu);
        std::fs::remove_file(&path)?;
        Ok(enc?.encode(&Tensor::ones((1, 3, 8, 8), DType::F32, &Device::Cpu)?)?.dim(1)?)
    }

    #[test]
    fn a_tower_with_parts_the_encoder_ignores_is_refused() -> Result<()> {
        // Audio tensors of a combined file and SigLIP's pooling head are fine.
        assert_eq!(encode("plain", &[])?, 4);
        for (case, changes, says) in [
            ("pre_ln", vec![("v.pre_ln.weight", Some(&[8usize][..]))], "v.pre_ln.weight"),
            ("class", vec![("v.class_embd", Some(&[8][..]))], "v.class_embd"),
            ("scale", vec![("v.blk.0.ls1.weight", Some(&[8][..]))], "vision.layers.0.ls1.weight"),
            ("gamma", vec![("v.blk.0.gamma_1", Some(&[8][..]))], "v.blk.0.gamma_1"),
            ("projector", vec![("mm.model.fc.weight", Some(&[8, 8][..]))], "mm.model.fc.weight"),
            // CLIP: a position for the class token too.
            ("positions", vec![("v.position_embd.weight", Some(&[5, 8][..]))], "5 positions for the 4 patches"),
            ("table", vec![("v.position_embd.weight", Some(&[4, 6][..]))], "position table"),
            ("bias", vec![("v.patch_embd.bias", Some(&[7][..]))], "bias has 7"),
            ("ffn_bias", vec![("v.blk.0.ffn_up.bias", Some(&[7][..]))], "ffn_up"),
            ("some_bias", vec![("v.blk.0.attn_q.bias", Some(&[8][..]))], "only some"),
        ] {
            match encode(case, &changes) {
                Ok(n) => panic!("{case}: accepted ({n} embeddings)"),
                Err(e) => assert!(format!("{e:#}").contains(says), "{case}: {e:#}"),
            }
        }
        Ok(())
    }

    #[test]
    fn hugging_face_tensors_without_a_use_are_listed() -> Result<()> {
        let t = Tensor::zeros(2, DType::F32, &Device::Cpu)?;
        let raw = |names: &[&str]| names.iter().map(|n| (n.to_string(), t.clone())).collect::<HashMap<_, _>>();
        let known = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.position_ids",
            "vision_tower.vision_model.head.probe",
            "vision_tower.vision_model.encoder.layers.0.layer_norm1.weight",
            "multi_modal_projector.linear_1.weight",
            "model.position_embeddings.weight", // the text model's
        ];
        assert_eq!(normalize_vision_tensors(raw(&known), 1, &Device::Cpu)?.1, Vec::<String>::new());
        for clip in ["vision_tower.vision_model.embeddings.class_embedding", "vision_tower.vision_model.pre_layrnorm.weight"] {
            assert_eq!(normalize_vision_tensors(raw(&[known[0], clip]), 1, &Device::Cpu)?.1, [clip]);
        }
        Ok(())
    }
}
