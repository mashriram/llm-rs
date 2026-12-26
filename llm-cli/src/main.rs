//! Unified CLI entrypoint for `llm` (llm-rs).
//!
//! Subcommands:
//!   - `llm serve <model>`   — OpenAI-compatible HTTP server
//!   - `llm chat <model>`    — Interactive multi-turn chat (text, /image, /audio)
//!   - `llm run <model>`     — Single-prompt generation with throughput metrics
//!   - `llm pull <model>`    — Download models from Hugging Face Hub
//!   - `llm devices`         — Hardware & backend auto-detection report
//!   - `llm bench <model>`   — Single-stream & concurrent serving benchmark
//!   - `llm ui`              — Web page: download, load, serve, chat, metrics
//!   - `llm update`          — Get the newest release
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

    /// List the models and adapters on this computer
    List(commands::manage::Folders),

    /// Delete a model from this computer
    Rm(commands::manage::RmArgs),

    /// Search Hugging Face for models
    Search { text: String },

    /// List, print or delete the chats saved by `llm ui`
    Chats {
        #[command(subcommand)]
        command: llm_cli::ui::manage::Chats,
        /// SQLite file with the chats (default: the user's data folder)
        #[arg(long, global = true)]
        file: Option<std::path::PathBuf>,
    },

    /// List, add or remove the tools models can use in `llm ui`
    Tools {
        #[command(subcommand)]
        command: llm_cli::ui::manage::ToolsCommand,
    },

    /// Detect and display this machine's hardware profile (CUDA, Metal, CPU SIMD, RAM, VRAM)
    Devices,

    /// Get the newest release of llm-rs
    Update(llm_cli::update::UpdateArgs),

    /// Benchmark single-stream and concurrent throughput on a real model
    Bench(commands::bench::BenchArgs),

    /// Watch a running server: throughput, requests, KV cache, memory (also in a browser at /dashboard)
    Dashboard {
        /// Address of the server
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,

        /// The server's API key, if it has one (also reads LLM_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
    },

    /// Open a local web page to download, load, serve, chat with and watch models
    Ui(llm_cli::ui::UiArgs),

    /// Execute any declarative Graph IR or HF-exported ATen IR model (graph.ir.json)
    Graph(commands::graph::GraphArgs),
}

/// One CPU worker per physical core unless the user chose a number. The
/// kernels are limited by memory and vector units, which hyperthreads share:
/// on an 8-core/16-thread CPU, 16 workers decode at half the speed of 8.
/// macOS is left alone, where candle already counts performance cores.
fn default_cpu_workers() {
    let chosen = ["CANDLE_NUM_THREADS", "RAYON_NUM_THREADS"].iter().any(|v| std::env::var_os(v).is_some_and(|v| !v.is_empty()));
    if chosen || cfg!(target_os = "macos") {
        return;
    }
    let allowed = std::thread::available_parallelism().map_or(1, |n| n.get());
    let n = num_cpus::get_physical().clamp(1, allowed).to_string();
    std::env::set_var("CANDLE_NUM_THREADS", &n);
    std::env::set_var("RAYON_NUM_THREADS", &n);
}

fn main() -> anyhow::Result<()> {
    // Before any thread exists that could read the environment.
    default_cpu_workers();
    run()
}

#[tokio::main]
async fn run() -> anyhow::Result<()> {
    // Warnings show unless RUST_LOG says otherwise, apart from the output.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into());
    tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
    let cli = Cli::parse();

    match cli.command {
        Command::Serve(args) => commands::serve::execute(args).await,
        Command::Chat(args) => commands::chat::execute(args).await,
        Command::Run(args) => commands::run::execute(args).await,
        Command::Pull(args) => commands::pull::execute(args).await,
        Command::List(folders) => commands::manage::list(folders),
        Command::Rm(args) => commands::manage::rm(args),
        Command::Search { text } => commands::manage::search(&text).await,
        Command::Chats { command, file } => llm_cli::ui::manage::chats(command, file),
        Command::Tools { command } => llm_cli::ui::manage::tools(command),
        Command::Devices => {
            commands::devices::execute();
            Ok(())
        }
        Command::Update(args) => llm_cli::update::execute(args).await,
        Command::Bench(args) => commands::bench::execute(args).await,
        Command::Dashboard { url, api_key } => {
            let key = api_key.or_else(|| std::env::var("LLM_API_KEY").ok()).filter(|k| !k.is_empty());
            llm_cli::dashboard::run_terminal(&url, key.as_deref()).await
        },
        Command::Ui(args) => llm_cli::ui::execute(args).await,
        Command::Graph(args) => commands::graph::execute(args),
    }
}
