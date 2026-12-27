//! llm-cli library: the OpenAI-compatible server and the shared pieces the
//! CLI commands use (prompt rendering, model loading, generation loop).

mod api;
mod chat;
pub mod dashboard;
mod generation;
mod loading;
mod media;
pub mod draft;
pub mod models;
mod prompt;
mod server;
pub mod structured;
mod tools;
pub mod ui;
pub mod update;

pub use api::*;
pub use chat::chat_completions;
pub use generation::*;
pub use loading::*;
pub use media::*;
pub use prompt::*;
pub use server::*;
pub use tools::*;
