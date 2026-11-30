//! Unified CLI entrypoint for `llm` (llm-rs).
//!
//! Subcommands:
//!   - `llm serve <model>`   — OpenAI-compatible HTTP server
//!   - `llm chat <model>`    — Interactive multi-turn chat (text, /image, /audio)
//!   - `llm run <model>`     — Single-prompt generation with throughput metrics
//!   - `llm pull <model>`    — Download models from Hugging Face Hub
//!   - `llm devices`         — Hardware & backend auto-detection report
//!   - `llm bench <model>`   — Single-stream & concurrent serving benchmark
//!   - `llm graph <dir>`     — Execute declarative Graph IR / HF-exported ATen IR

mod commands;

use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "llm",
    author,
    version,
    about = "High-performance, model-agnostic, hardware-aware LLM inference engine",
    long_about = None,
    propagate_version = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Start the OpenAI-compatible HTTP inference server (/v1/chat/completions, /health, /ready, /metrics)
    Serve(commands::serve::ServeArgs),

    /// Start an interactive multi-turn chat session (supports /image and /audio)
    Chat(commands::chat::ChatArgs),

    /// Run a single prompt and print the response with throughput statistics
    Run(commands::run::RunArgs),

    /// Download a model from the Hugging Face Hub with hardware-aware quant selection
    Pull(commands::pull::PullArgs),

    /// Detect and display this machine's hardware profile (CUDA, Metal, CPU SIMD, RAM, VRAM)
    Devices,

    /// Benchmark single-stream and concurrent throughput on a real model
    Bench(commands::bench::BenchArgs),

    /// Execute any declarative Graph IR or HF-exported ATen IR model (graph.ir.json)
    Graph(commands::graph::GraphArgs),
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();

    match cli.command {
        Command::Serve(args) => commands::serve::execute(args).await,
        Command::Chat(args) => commands::chat::execute(args).await,
        Command::Run(args) => commands::run::execute(args).await,
        Command::Pull(args) => commands::pull::execute(args).await,
        Command::Devices => {
            commands::devices::execute();
            Ok(())
        }
        Command::Bench(args) => commands::bench::execute(args).await,
        Command::Graph(args) => commands::graph::execute(args),
    }
}
