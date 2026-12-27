//! End-to-end Vulkan `LlmBackend` backed by `llm_kernel::VulkanContext` (WGSL via `wgpu`).
//!
//! Executes dense `MatMul`, `RMSNorm`, `SiLU`, and `Softmax` compute kernels on any
//! Vulkan-capable GPU (AMD Radeon, Intel Arc, Qualcomm Adreno, NVIDIA Vulkan ICD)
//! while reusing `CandleBackend`'s universal model loader (GGUF, SafeTensors, ATen IR),
//! paged KV cache, RoPE, and multimodal pipeline.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Tensor};
use llm_kernel::{VulkanContext, VulkanDeviceInfo};

use crate::backend::LlmBackend;
use crate::backends::candle::CandleBackend;
use crate::types::*;

/// First-class `LlmBackend` implementation dispatching compute kernels to Vulkan (WGSL).
pub struct VulkanBackend {
    vk: Arc<VulkanContext>,
    inner: CandleBackend,
}

impl VulkanBackend {
    /// Initialize a Vulkan GPU context via `llm_kernel::VulkanContext::new()` and
    /// attach it to the compute graph executor.
    pub fn new() -> Result<Self> {
        let vk = Arc::new(VulkanContext::try_new()?);
        tracing::info!(
            "VulkanBackend initialized on '{}' ({}, vendor 0x{:04x})",
            vk.info.name,
            vk.info.backend,
            vk.info.vendor
        );
        let inner = CandleBackend::new_vulkan(Arc::clone(&vk));
        Ok(Self { vk, inner })
    }

    /// Return the active Vulkan GPU adapter info.
    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.vk.info
    }
}

impl LlmBackend for VulkanBackend {
    fn load_weights(&mut self, path: &Path) -> Result<ModelMeta> {
        self.inner.load_weights(path)
    }

    fn forward_pass(&self, batch: &BatchInput) -> Result<BatchOutput> {
        self.inner.forward_pass(batch)
    }

    fn sample(
        &self,
        logits: &[f32],
        params: &SampleParams,
        token_history: &[TokenId],
    ) -> Result<TokenId> {
        self.inner.sample(logits, params, token_history)
    }

    fn kv_cache_config(&self) -> KvCacheConfig {
        self.inner.kv_cache_config()
    }

    fn name(&self) -> &str {
        "vulkan-wgpu"
    }

    fn clear_sequence(&self, seq_id: SeqId) {
        self.inner.clear_sequence(seq_id);
    }

    fn supports_prefix_reuse(&self) -> bool {
        self.inner.supports_prefix_reuse()
    }

    fn begin_sequence(&self, seq_id: SeqId, cached_tokens: usize) -> Result<()> {
        self.inner.begin_sequence(seq_id, cached_tokens)
    }

    fn supports_rewind(&self) -> bool {
        self.inner.supports_rewind()
    }

    fn rewind(&self, seq_id: SeqId, tokens: usize) -> Result<()> {
        self.inner.rewind(seq_id, tokens)
    }

    fn release_blocks(&self, blocks: &[BlockId]) {
        self.inner.release_blocks(blocks);
    }

    fn supports_adapters(&self) -> bool {
        self.inner.supports_adapters()
    }

    fn load_adapter(&self, id: crate::adapter::AdapterId, path: &std::path::Path) -> Result<()> {
        self.inner.load_adapter(id, path)
    }

    fn check_adapters(&self, mix: &crate::adapter::AdapterMix) -> Result<()> {
        self.inner.check_adapters(mix)
    }

    fn unload_adapter(&self, id: crate::adapter::AdapterId) {
        self.inner.unload_adapter(id)
    }

    fn max_running_sequences(&self) -> Option<usize> {
        self.inner.max_running_sequences()
    }

    fn release_cached_memory(&self) {
        self.inner.release_cached_memory();
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        self.inner.eos_token_ids()
    }

    fn set_explicit_dequantize(&mut self, val: bool) {
        self.inner.set_explicit_dequantize(val);
    }

    fn set_use_vram_embeddings(&mut self, val: bool) {
        self.inner.set_use_vram_embeddings(val);
    }
}

// ---------------------------------------------------------------------------
// Candle Tensor <-> Vulkan WGSL compute bridges (per-call upload/readback;
// the serving path uses resident weights via `VulkanContext::matmul_weight`,
// these remain as tested references for the standalone kernels).
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "vulkan"))]
/// Execute `A [..., K] @ B [K, N] -> [..., N]` on the Vulkan GPU.
pub(crate) fn vulkan_matmul(vk: &VulkanContext, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let orig_dtype = a.dtype();
    let dev = a.device();
    let a_dims = a.dims();
    let k = *a_dims
        .last()
        .ok_or_else(|| anyhow::anyhow!("vulkan_matmul: empty input shape"))?;
    let m: usize = a_dims[..a_dims.len() - 1].iter().product();
    let (bk, n) = b.dims2()?;
    if bk != k {
        anyhow::bail!("vulkan_matmul: shape mismatch a={a_dims:?}, b=({bk}, {n})");
    }

    let a_vec: Vec<f32> = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let b_vec: Vec<f32> = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let out_vec = vk.matmul(&a_vec, &b_vec, m, k, n)?;

    let mut out_dims = a_dims[..a_dims.len() - 1].to_vec();
    out_dims.push(n);
    let out = Tensor::from_vec(out_vec, out_dims, dev)?;
    if orig_dtype == DType::F32 {
        Ok(out)
    } else {
        Ok(out.to_dtype(orig_dtype)?)
    }
}

#[cfg(all(test, feature = "vulkan"))]
/// Execute row-wise RMSNorm on the Vulkan GPU.
pub(crate) fn vulkan_rmsnorm(
    vk: &VulkanContext,
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let dev = x.device();
    let x_dims = x.dims().to_vec();
    let cols = *x_dims
        .last()
        .ok_or_else(|| anyhow::anyhow!("vulkan_rmsnorm: empty input shape"))?;
    let rows: usize = x_dims[..x_dims.len() - 1].iter().product();

    let x_vec: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let w_vec: Vec<f32> = weight.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let out_vec = vk.rmsnorm(&x_vec, &w_vec, rows, cols, eps)?;

    let out = Tensor::from_vec(out_vec, x_dims, dev)?;
    if orig_dtype == DType::F32 {
        Ok(out)
    } else {
        Ok(out.to_dtype(orig_dtype)?)
    }
}

#[cfg(all(test, feature = "vulkan"))]
/// Execute element-wise SiLU on the Vulkan GPU.
pub(crate) fn vulkan_silu(vk: &VulkanContext, x: &Tensor) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let dev = x.device();
    let x_dims = x.dims().to_vec();
    let x_vec: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let out_vec = vk.silu(&x_vec)?;
    let out = Tensor::from_vec(out_vec, x_dims, dev)?;
    if orig_dtype == DType::F32 {
        Ok(out)
    } else {
        Ok(out.to_dtype(orig_dtype)?)
    }
}

/// Execute last-dimension Softmax on the Vulkan GPU.
pub fn vulkan_softmax(vk: &VulkanContext, x: &Tensor) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let dev = x.device();
    let x_dims = x.dims().to_vec();
    let cols = *x_dims
        .last()
        .ok_or_else(|| anyhow::anyhow!("vulkan_softmax: empty input shape"))?;
    let rows: usize = x_dims[..x_dims.len() - 1].iter().product();

    let x_vec: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let out_vec = vk.softmax(&x_vec, rows, cols)?;
    let out = Tensor::from_vec(out_vec, x_dims, dev)?;
    if orig_dtype == DType::F32 {
        Ok(out)
    } else {
        Ok(out.to_dtype(orig_dtype)?)
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn vulkan_backend_tensor_bridges_match_candle_cpu() -> Result<()> {
        let Ok(backend) = VulkanBackend::new() else {
            // Headless CI without Vulkan ICD: skip gracefully.
            return Ok(());
        };
        assert_eq!(backend.name(), "vulkan-wgpu");
        let vk = &backend.vk;
        let dev = Device::Cpu;

        // 3D MatMul: [1, 3, 4] @ [4, 2] -> [1, 3, 2]
        let a = Tensor::arange(1f32, 13., &dev)?.reshape((1, 3, 4))?;
        let b = Tensor::arange(0.5f32, 8.5, &dev)?.reshape((4, 2))?;
        let got_mm = vulkan_matmul(vk, &a, &b)?;
        let exp_mm = a.reshape((3, 4))?.matmul(&b)?.reshape((1, 3, 2))?;
        let diff_mm = (got_mm - exp_mm)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_mm < 1e-4, "vulkan_matmul diff={diff_mm}");

        // RMSNorm: [1, 3, 4]
        let w = Tensor::new(&[1.1f32, 0.9, 1.05, 0.95], &dev)?;
        let got_rms = vulkan_rmsnorm(vk, &a, &w, 1e-5)?;
        let exp_rms = candle_nn::Module::forward(&candle_nn::RmsNorm::new(w, 1e-5), &a)?;
        let diff_rms = (got_rms - exp_rms)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_rms < 1e-4, "vulkan_rmsnorm diff={diff_rms}");

        // SiLU: [1, 3, 4]
        let got_silu = vulkan_silu(vk, &a)?;
        let exp_silu = candle_nn::ops::silu(&a)?;
        let diff_silu = (got_silu - exp_silu)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_silu < 1e-4, "vulkan_silu diff={diff_silu}");

        // Softmax: [1, 3, 4]
        let got_sm = vulkan_softmax(vk, &a)?;
        let exp_sm = candle_nn::ops::softmax_last_dim(&a)?;
        let diff_sm = (got_sm - exp_sm)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_sm < 1e-4, "vulkan_softmax diff={diff_sm}");
        Ok(())
    }
}
