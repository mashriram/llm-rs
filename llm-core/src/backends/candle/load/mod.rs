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
    /// Precomputed RoPE frequencies shipped with the checkpoint.
    pub config_rope_freqs: Option<Tensor>,
}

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
        let is_gguf = path.is_file()
            && path.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
        self.weights_from_gguf = is_gguf;
        self.tp_plan = None;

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
        let LoadedTensors { mut weights, quantized_weights, packed_qmatmuls, config_rope_freqs } = loaded;

        let graph = self.build_model_graph(path, is_gguf, &mut meta, &mut weights, &quantized_weights, packed_qmatmuls)?;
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
        self.plan_execution()?;
        self.attach_media_encoders(path, &mut meta)?;
        self.meta = Some(meta.clone());

        Ok(meta)
    }
}
