//! Portable, hardware-aware compute kernels for `llm-rs`.
//!
//! All heavy tensor/operator kernels live here so `llm-core` stays focused on
//! model loaders, graph IR & fusion, KV cache management, and orchestration:
//!
//! - `aten`: PyTorch core-ATen operator executor (206+ ops, dynamic `SYM_SEQ_LEN`).
//! - `vulkan`: Real Vulkan / WGSL GPU compute shaders (`matmul`, `rmsnorm`, `silu`, `softmax`).
//! - `flash_paged`: Paged KV-cache block-table scatter & fused FlashAttention varlen paged.
//! - `moe`: Strictly sparse & fused quantized CUDA `indexed_moe_forward` MoE kernels.
//! - `mamba2`: Mamba-2 State Space Duality (SSD) recurrent mixer kernel.
//! - `deltanet`: Gated DeltaNet recurrent linear-attention kernel.
//! - `ssm_pool`: Fixed-address GPU state pools for recurrent layers.
//! - `linear`: Quantized `QMatMul` packing & linear projection helpers.
//! - `gpu_sampler`: On-device sampling (temperature, top-k, top-p, repetition penalty).

use serde::{Deserialize, Serialize};

pub type SeqId = u64;

/// MLP gated activation family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HiddenAct {
    SiLU,
    /// The tanh approximation.
    GeLU,
    /// `x * Phi(x)`.
    GeLUExact,
    ReLU2,
}

/// KV-cache storage dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvDtype {
    F16,
    BF16,
    Q8,
    Q4,
}

/// Sampling parameters shared by the scheduler, GPU sampler, and HTTP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleParams {
    pub temperature: f32,        // 0.0 = greedy
    pub top_p: f32,              // nucleus sampling threshold
    pub top_k: usize,            // 0 = disabled
    pub repetition_penalty: f32, // 1.0 = disabled
    pub max_new_tokens: usize,
    /// Keep generating past end-of-sequence tokens until `max_new_tokens`
    /// (fixed-length benchmarking; vLLM's `ignore_eos`).
    #[serde(default)]
    pub ignore_eos: bool,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            max_new_tokens: 512,
            ignore_eos: false,
        }
    }
}

pub mod aten;
#[cfg(feature = "cuda")]
mod cuda_qmatmul;
pub mod deltanet;
pub mod flash_paged;
pub mod fused_delta;
pub mod fused_elementwise;
pub mod fused_mamba2;
pub mod fused_step;
#[cfg(any(feature = "cuda", feature = "metal"))]
mod launch_checks;
#[cfg(feature = "metal")]
pub mod fused_metal;
pub mod gpu_sampler;
pub mod group_q4;
pub mod linear;
pub mod mamba2;
pub mod recurrence;
pub mod cpu_attention;
pub mod cpu_experts;
pub mod cpu_qgemv;
pub mod cpu_qmat;
mod cpu_simd;
pub mod cpu_recurrence;
pub mod weight_view;
pub mod moe_indexed;
#[cfg(feature = "cuda")]
pub mod moe_route;
pub mod paged_compressed;
pub mod quantize;
pub mod ssm_conv;
pub mod moe;
pub mod ssm_pool;
pub mod vulkan;
pub mod vulkan_quant;

pub use vulkan::{VulkanContext, VulkanDeviceInfo, VK_MATMUL_MAX_BATCH};
pub use vulkan_quant::VkWeightFormat;
