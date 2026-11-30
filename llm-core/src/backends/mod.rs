pub mod candle;
pub mod vision;
pub mod audio;

// Internal sub-modules — not exposed through `pub use`; imported by candle.rs.
pub(crate) mod attention;
pub(crate) mod deltanet;
pub(crate) mod ir_ops;
pub(crate) mod linear;
pub(crate) mod mamba2;
pub(crate) mod moe;
pub(crate) mod multimodal;
pub(crate) mod weights;
pub(crate) mod flash_paged;
pub(crate) mod cuda_graph;
pub(crate) mod ssm_pool;
pub mod aten;
pub(crate) mod gpu_sampler;
