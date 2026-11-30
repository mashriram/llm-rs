//! Portable compute kernels for `llm-rs`:
//!
//! - `vulkan`: Real Vulkan / WGSL GPU compute shaders (`matmul`, `rmsnorm`, `silu`,
//!   `softmax`) powered by `wgpu` (compiled when `--features vulkan` is enabled;
//!   zero-cost stub otherwise).
//! - Core ATen operator kernel dispatch lives alongside the hardware kernels so
//!   `llm-core` stays focused on model graphs, KV caches, and serving orchestration.

pub mod vulkan;

pub use vulkan::{VulkanContext, VulkanDeviceInfo};
