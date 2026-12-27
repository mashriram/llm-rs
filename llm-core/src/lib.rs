pub mod types;
pub use llm_kernel;

/// Return detected Vulkan GPU adapter info when compiled with `--features vulkan`.
pub fn vulkan_adapter_info() -> Option<llm_kernel::VulkanDeviceInfo> {
    llm_kernel::VulkanContext::detect_adapter()
}
pub mod backend;
pub mod loader;
pub mod model;
pub mod backends;
pub mod sampler;
pub mod tokenizer;
pub mod metadata;
pub mod graph;
pub mod constraint;
pub mod conv_template;
pub mod quantization;
pub mod profile;
pub mod media;
pub mod tp;
pub mod adapter;
