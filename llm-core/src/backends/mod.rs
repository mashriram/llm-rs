pub mod candle;
pub mod vulkan_backend;
pub mod vision;
pub mod audio;
pub mod aten;

// Core compute kernels live in `llm-kernel` and are re-exported here for internal use.
pub(crate) use llm_kernel::{
    deltanet, flash_paged, gpu_sampler, linear, mamba2, moe, ssm_pool,
};

// Backend-specific orchestrator helpers.
pub(crate) mod attention;
pub(crate) mod cuda_graph;
pub(crate) mod kv_cache;
pub(crate) mod ir_ops;
pub(crate) mod multimodal;
pub(crate) mod weights;

/// Tokens in one block of a paged KV cache.
pub use llm_kernel::flash_paged::PAGED_BLOCK_SIZE;
