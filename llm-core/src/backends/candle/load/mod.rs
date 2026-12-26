//! Model loading: format detection (GGUF, HF safetensors, ATen IR), weight
//! placement under the device memory budget, graph build, and the post-load
//! passes (dense/quantized matmul preparation, MoE expert layout, Vulkan
//! upload, CUDA-graph eligibility).

use super::*;

mod dense;
mod device;
mod gguf;
mod graph;
mod hf;
mod hf_quant;
mod kv;
mod media;
pub(super) mod merge;
mod placement;
mod plan;
mod quantized;

/// Tensors read from a checkpoint, before placement into the backend.
#[derive(Default)]
pub(super) struct LoadedTensors {
    /// Dense (or dequantized) tensors by name.
    pub weights: HashMap<String, Tensor>,
    /// GGUF quantized tensors, kept in block format.
    pub quantized_weights: HashMap<String, candle_core::quantized::QTensor>,
    /// Dense weights re-packed into quantized matmuls at load.
    pub packed_qmatmuls: HashMap<String, QMatMul>,
    /// 4-bit layers kept in their checkpoint's own codes and scales.
    pub group_q4: HashMap<String, llm_kernel::group_q4::GroupQ4>,
    /// Precomputed RoPE frequencies shipped with the checkpoint.
    pub config_rope_freqs: Option<Tensor>,
}

/// The GPU shares the CPU's memory and cannot run the whole model, so every
/// step would wait for both in turn: slower than the CPU alone.
#[derive(Debug)]
pub(super) struct SlowOnVulkan(pub String);

impl std::fmt::Display for SlowOnVulkan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "this model runs on the CPU, which is faster here: {}", self.0)
    }
}

impl std::error::Error for SlowOnVulkan {}

impl CandleBackend {
    /// Loads the model at `path` (a `.gguf` file or an HF model directory):
    /// 1. pick device, compute dtype and weight budget (`device.rs`);
    /// 2. read metadata and tensors (`gguf.rs` / `hf.rs`);
    /// 3. build the compute graph (`graph.rs`);
    /// 4. prepare dense weights and configure the KV cache (`dense.rs`, `kv.rs`);
    /// 5. install state, prepare quantized weights (`quantized.rs`), merge
    ///    sibling dense matmuls (`merge.rs`);
    /// 6. decide the execution plan: Vulkan upload, CUDA graphs (`plan.rs`);
    /// 7. attach media encoders (`media.rs`).
    pub(super) fn load_model(&mut self, path: &Path) -> Result<ModelMeta> {
        if self.vk_choice == VkChoice::Declined {
            self.vk_choice = VkChoice::Auto;
        }
        match self.load_on_device(path) {
            Err(e) if e.is::<SlowOnVulkan>() => {
                println!("  [vulkan] {e}. LLM_FORCE_VULKAN=1 uses the GPU anyway.");
                // Weights were laid out for the GPU: start over for the CPU.
                let mut fresh = Self::new();
                fresh.custom_mmproj_path = self.custom_mmproj_path.take();
                fresh.vk_choice = VkChoice::Declined;
                *self = fresh;
                self.load_on_device(path)
            }
            other => other,
        }
    }

    fn load_on_device(&mut self, path: &Path) -> Result<ModelMeta> {
        let is_gguf = path.is_file()
            && path.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
        self.weights_from_gguf = is_gguf;
        self.tp_plan = None;
        self.host_tables.clear();
        self.vision_probe = None;

        self.select_device(path)?;

        let mut loaded = LoadedTensors::default();
        let mut meta = if is_gguf {
            self.read_gguf(path, &mut loaded)?
        } else {
            self.read_hf(path, &mut loaded)?
        };
        if let Some(plan) = &self.tp_plan {
            plan.localize_meta(&mut meta)?;
        }
        let LoadedTensors { mut weights, quantized_weights, packed_qmatmuls, group_q4, config_rope_freqs } = loaded;
        self.group_q4 = group_q4;

        let (mut graph, ir_check) = self.build_model_graph(path, is_gguf, &mut meta, &mut weights, &quantized_weights, packed_qmatmuls)?;
        drop_zero_biases(&mut graph, &weights)?;
        self.repack_shared_group_q4(&graph)?;
        self.prepare_dense_weights(&mut weights, &graph, config_rope_freqs)?;
        let kv_cache = self.configure_kv(&graph, &meta)?;

        self.weights = weights;
        self.quantized_weights = quantized_weights;
        log_weight_placement(&self.weights, &self.device);
        self.graph = Some(graph);
        *self.evict_plan.lock() = std::sync::Arc::new(Vec::new());
        self.norm_w_cache.lock().clear();
        self.meta = Some(meta.clone());
        self.kv_cache = Some(Mutex::new(kv_cache));

        self.prepare_quantized_weights()?;
        self.merge_sibling_matmuls()?;
        // Before the KV cache and activations are allocated in between.
        llm_kernel::weight_view::release_device_memory(&self.device)?;
        self.plan_execution()?;
        self.center_stored_keys()?;
        self.attach_media_encoders(path, &mut meta)?;
        self.reserve_requested_kv(&meta)?;
        self.meta = Some(meta.clone());
        llm_kernel::weight_view::release_freed_memory();
        if let Some(check) = ir_check {
            self.run_ir_check(&check)?;
        }

        Ok(meta)
    }
}

/// Weights the graph's plain matmuls read.
pub(super) fn matmul_weights(graph: &ComputeGraph) -> impl Iterator<Item = &str> {
    graph.ops.iter().filter_map(|op| match op {
        Operator::MatMul { weight, .. } => Some(weight.as_str()),
        _ => None,
    })
}

/// Some exporters (GPTQ tools) write an all-zero bias for layers that have
/// none. Adding it would cost a kernel per layer and step.
fn drop_zero_biases(graph: &mut ComputeGraph, weights: &HashMap<String, Tensor>) -> Result<()> {
    let mut dropped = 0;
    for op in &mut graph.ops {
        let Operator::MatMul { bias, .. } = op else { continue };
        let Some(b) = bias.as_ref().and_then(|b| weights.get(b)) else { continue };
        if b.elem_count() > 0 && b.to_dtype(DType::F32)?.abs()?.max_all()?.to_scalar::<f32>()? == 0.0 {
            *bias = None;
            dropped += 1;
        }
    }
    if dropped > 0 {
        println!("  [matmul] {dropped} all-zero biases dropped");
    }
    Ok(())
}
