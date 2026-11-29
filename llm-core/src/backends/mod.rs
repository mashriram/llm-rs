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

use parking_lot::Mutex;

/// Global active image path for the current inference request.
/// Set by the CLI/server before calling `forward_pass`.
pub static ACTIVE_IMAGE_PATH: Mutex<Option<String>> = Mutex::new(None);

/// Global active audio path for the current inference request.
pub static ACTIVE_AUDIO_PATH: Mutex<Option<String>> = Mutex::new(None);
