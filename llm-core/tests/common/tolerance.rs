//! Apart from `reference.rs`, which crates without these features include too.

/// Largest difference allowed, relative to the largest logit. Accelerators
/// compute in BF16, in which transformers itself is up to 3.4e-2 away from its
/// own F32 logits on these models (OLMo 3); with `LLM_ACT_DTYPE=f32` they are
/// held to the same limit as the CPU. An M4 Pro rounds OLMo 3 to 4.7e-2, and to
/// 2e-6 in F32. Vulkan has its weights and KV cache in
/// F16, everything else in F32.
pub fn tolerance() -> f32 {
    let halves = cfg!(any(feature = "cuda", feature = "metal")) && std::env::var("LLM_ACT_DTYPE").as_deref() != Ok("f32");
    if halves && cfg!(feature = "metal") {
        5e-2
    } else if halves {
        4e-2
    } else if cfg!(feature = "vulkan") {
        4e-3
    } else {
        1e-4
    }
}
