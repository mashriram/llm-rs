use std::net::SocketAddr;
use std::sync::Arc;
use clap::Args;
use tracing::info;

use llm_scheduler::engine::ServingEngine;
use llm_cluster::collective::{Control, TcpGroup};
use llm_cluster::tp_backend::{run_worker, TpLeader};
use llm_cluster::tensor_parallel::TensorParallelConfig;
use llm_cli::{
    create_router_with_config, log_compiled_backend_support, load_candle_backend_on_device_tp,
    resolve_tokenizer_path, AppState, ServerConfig, DEFAULT_MAX_BODY_BYTES,
    DEFAULT_MAX_TOKENS_LIMIT,
};

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder.
    #[arg(value_name = "MODEL")]
    pub model_path: String,

    /// Address or host name of the interface to listen on.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// TCP port to listen on.
    #[arg(short, long, default_value_t = 8080)]
    pub port: u16,

    /// A tokenizer.json, or a GGUF file to take the tokenizer from. Default: the one next to MODEL, else the one inside it.
    #[arg(long = "tokenizer", alias = "tokenizer-path")]
    pub tokenizer_path: Option<String>,

    /// Number of KV-cache blocks to preallocate in the scheduler pool.
    #[arg(long, default_value_t = 1024)]
    pub block_pool_size: usize,

    /// Tokens of context to make room for, over all running requests (e.g.
    /// 131072). Sets the block pool and, unless LLM_KV_DTYPE says otherwise,
    /// picks the widest KV format that fits this device's free memory.
    #[arg(long, conflicts_with = "block_pool_size")]
    pub context: Option<usize>,

    /// Small model that writes ahead, for faster answers: a name or path, or
    /// `auto` to look for one on this computer. Takes extra memory, and is
    /// used only while it is measured to be the fastest way
    #[arg(long, value_name = "auto|off|MODEL", default_value = "off")]
    pub draft: String,

    /// Most tokens to guess ahead from repeated text and check in one step; 0
    /// turns guessing off. Used only while it is faster
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=16))]
    pub guess_tokens: Option<u8>,

    /// Reject (400 Bad Request) any request whose `max_tokens` exceeds this limit.
    #[arg(long, default_value_t = DEFAULT_MAX_TOKENS_LIMIT)]
    pub max_tokens_limit: usize,

    /// Reject request bodies larger than this many bytes.
    #[arg(long, default_value_t = DEFAULT_MAX_BODY_BYTES)]
    pub max_body_bytes: usize,

    /// Explicit dequantize mode (slower, uses F16 weights).
    #[arg(long, default_value_t = false)]
    pub explicit_dequantize: bool,

    /// Force embedding tables to VRAM (GPU) instead of CPU system RAM.
    #[arg(long, default_value_t = false)]
    pub use_vram_embeddings: bool,

    /// Explicit path to multimodal projector (mmproj) GGUF file.
    #[arg(long = "mmproj", alias = "mmproj-path")]
    pub mmproj_path: Option<String>,

    /// API key required on /v1/*, /metrics and the dashboard. A browser asks for
    /// it as a password. Better set as LLM_API_KEY: other users of this computer
    /// can see a program's arguments.
    #[arg(long)]
    pub api_key: Option<String>,

    /// Requests that may wait for their turn; more get 429 Too Many Requests.
    #[arg(long, default_value_t = llm_scheduler::engine::DEFAULT_MAX_WAITING)]
    pub max_waiting: usize,

    /// Per-request generation timeout in seconds (default: 300).
    #[arg(long, default_value_t = 300)]
    pub request_timeout_secs: u64,

    /// Tensor-parallel world size (number of GPUs/ranks; default: 1).
    #[arg(long, default_value_t = 1)]
    pub tp_size: usize,

    /// Tensor-parallel rank of this server process in `0..tp_size` (default: 0).
    #[arg(long, default_value_t = 0)]
    pub tp_rank: usize,

    /// Comma-separated `host:port` ring addresses for all `tp_size` ranks
    /// (required when `--tp-size > 1`, e.g. `127.0.0.1:29500,127.0.0.1:29501`).
    /// Give every rank the same model and options. Between machines, set the
    /// same secret LLM_TP_KEY on each and use a network you trust: the traffic
    /// is not encrypted.
    #[arg(long, value_delimiter = ',')]
    pub tp_peers: Vec<String>,

    /// Explicit CUDA GPU ordinal to bind this rank to (defaults to `--tp-rank`).
    #[arg(long)]
    pub gpu_id: Option<usize>,

    /// Fine-tuning adapter to serve, as NAME=PATH (PEFT directory or
    /// llama.cpp LoRA .gguf); repeatable. Requests select it with
    /// `"model": "NAME"`.
    #[arg(long = "lora", value_name = "NAME=PATH")]
    pub lora: Vec<String>,

    /// Blend of `--lora` adapters with their weights, chosen like an adapter:
    /// `--blend legal-fr=legal:0.7,french:0.3`. Repeatable.
    #[arg(long = "blend", value_name = "NAME=ADAPTER:WEIGHT,...")]
    pub blend: Vec<String>,

    /// Directory clients may load adapters from at run time through
    /// `POST /v1/load_lora_adapter` (disabled when unset).
    #[arg(long)]
    pub lora_dir: Vec<std::path::PathBuf>,

    /// How exactly the context is kept in GPU memory; smaller types hold a
    /// longer one. `auto` picks what the model tolerates.
    #[arg(long, value_parser = ["auto", "full", "int8", "int4"])]
    pub kv_cache: Option<String>,

    /// Run on the CPU even if there is a GPU.
    #[arg(long)]
    pub cpu: bool,
}

/// `NAME=ADAPTER:WEIGHT,...`
fn parse_blend(spec: &str) -> anyhow::Result<(String, Vec<(String, f32)>)> {
    let part = |p: &str| p.split_once(':').and_then(|(name, w)| Some((name.trim().to_string(), w.trim().parse().ok()?)));
    spec.split_once('=')
        .and_then(|(name, parts)| Some((name.to_string(), parts.split(',').map(part).collect::<Option<Vec<_>>>()?)))
        .ok_or_else(|| anyhow::anyhow!("--blend expects NAME=ADAPTER:WEIGHT,ADAPTER:WEIGHT, got {spec:?}"))
}

/// Looks up `host` and `port`; an IPv4 address goes first, so that every rank
/// picks the same one for a name that has both kinds.
async fn address(host: &str, port: Option<u16>) -> anyhow::Result<SocketAddr> {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let found: Result<Vec<_>, _> = match port {
        Some(p) => tokio::net::lookup_host((bare, p)).await.map(Iterator::collect),
        None => tokio::net::lookup_host(host).await.map(Iterator::collect),
    };
    let found: Vec<SocketAddr> = found.map_err(|e| anyhow::anyhow!("{host:?} is not an address: {e}"))?;
    found.iter().find(|a| a.is_ipv4()).or(found.first()).copied().ok_or_else(|| anyhow::anyhow!("{host:?} has no address"))
}

pub async fn execute(mut args: ServeArgs) -> anyhow::Result<()> {
    // Taken out first, so that the log does not show it.
    let given_key = args.api_key.take();
    if given_key.as_deref().is_some_and(|k| k.trim().is_empty()) {
        anyhow::bail!("--api-key is empty; leave it out to serve without a key");
    }
    // Or a killed page would leave the model in memory, seen by nobody.
    llm_cli::ui::when_page_ends(|| std::process::exit(0));
    info!("Starting llm serve with args: {:?}", args);
    log_compiled_backend_support();

    let api_key = given_key
        .or_else(|| std::env::var("LLM_API_KEY").ok().filter(|s| !s.is_empty()));
    if api_key.is_some() {
        info!(
            "Bearer API-key authentication enabled on /v1/* (max_tokens={}, max_body_bytes={}, timeout={}s).",
            args.max_tokens_limit, args.max_body_bytes, args.request_timeout_secs
        );
    } else {
        tracing::warn!(
            "no --api-key configured on this server; pass --api-key or LLM_API_KEY before exposing \
             to untrusted networks (max_tokens={}, max_body_bytes={}, timeout={}s).",
            args.max_tokens_limit, args.max_body_bytes, args.request_timeout_secs
        );
    }

    // Before anything looks at the devices or the model.
    if let Some(kv) = &args.kv_cache {
        let name = match kv.as_str() {
            "int8" => "q8",
            "int4" => "q4",
            "full" => "f16",
            _ => "auto",
        };
        std::env::set_var("LLM_KV_DTYPE", name);
    }
    if args.cpu {
        std::env::set_var("LLM_FORCE_CPU", "1");
    }
    args.model_path = llm_cli::models::resolve(&args.model_path)?;
    let path = std::path::Path::new(&args.model_path);
    if !path.exists() {
        anyhow::bail!(
            "model file not found at {}: pass a valid --model-path",
            args.model_path
        );
    }

    // Before the model loads, which can take minutes.
    let addr = address(&args.host, Some(args.port)).await?;
    let mut peers = Vec::with_capacity(args.tp_peers.len());
    for p in &args.tp_peers {
        peers.push(address(p, None).await?);
    }

    let gpu_id = args.gpu_id.unwrap_or(args.tp_rank);
    let tp_cfg = TensorParallelConfig::new(
        args.tp_size,
        args.tp_rank,
        gpu_id,
        peers,
    )?;
    let (tp_group, control) = if tp_cfg.is_distributed() {
        info!(
            "Tensor parallel: rank {}/{} on GPU {}; waiting for peers {:?}...",
            tp_cfg.tp_rank, tp_cfg.tp_size, tp_cfg.device_id, tp_cfg.peers
        );
        let (rank, peers) = (tp_cfg.tp_rank, tp_cfg.peers.clone());
        let key = std::env::var("LLM_TP_KEY").unwrap_or_default();
        if key.is_empty() && peers.iter().any(|p| !p.ip().is_loopback()) {
            tracing::warn!("LLM_TP_KEY is not set: anyone who reaches the --tp-peers ports while the ranks start can join them");
        }
        let (g, c) = tokio::task::spawn_blocking(move || TcpGroup::connect(rank, &peers, &key)).await??;
        info!("Tensor parallel: all {} ranks connected", tp_cfg.tp_size);
        (Some(g), c)
    } else {
        (None, Control::Single)
    };

    // Read next to the weights: a large vocabulary takes over half a second.
    let (given, model) = (args.tokenizer_path.map(std::path::PathBuf::from), path.to_path_buf());
    let tokenizer = std::thread::spawn(move || -> anyhow::Result<_> {
        let file = match given {
            Some(p) => p,
            None => resolve_tokenizer_path(&model)?,
        };
        if !file.exists() {
            anyhow::bail!(
                "no tokenizer at {}",
                file.display()
            );
        }
        let t = llm_core::tokenizer::LlmTokenizer::from_file(&file)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer from {}: {:#}", file.display(), e))?;
        Ok((t, file))
    });

    if let Some(n) = args.guess_tokens {
        std::env::set_var("LLM_GUESS_TOKENS", n.to_string());
    }
    if let Some(tokens) = args.context {
        std::env::set_var("LLM_KV_TARGET_TOKENS", tokens.to_string());
    } else if args.draft != "off" && std::env::var_os("LLM_KV_TARGET_TOKENS").is_none() {
        // Two models share the memory: each takes all it will need now, so a
        // small one that does not fit is refused here, not in a request.
        std::env::set_var("LLM_KV_TARGET_TOKENS", (args.block_pool_size * llm_core::backends::PAGED_BLOCK_SIZE).to_string());
    }
    info!("Loading weights from {} (gpu_id={})...", args.model_path, gpu_id);
    let loaded = load_candle_backend_on_device_tp(
        path,
        args.explicit_dequantize,
        args.use_vram_embeddings,
        args.mmproj_path.map(std::path::PathBuf::from),
        gpu_id,
        tp_group.clone().map(|g| g as Arc<dyn llm_core::tp::Collective>),
    );
    let (backend, meta) = match (control, tp_group) {
        // Worker ranks serve no HTTP: they run rank 0's commands until it exits.
        (Control::Worker(ctl), Some(group)) => {
            tokio::task::spawn_blocking(move || run_worker(loaded, group, ctl)).await??;
            info!("Tensor parallel: rank 0 shut the group down");
            return Ok(());
        }
        (Control::Leader(workers), Some(group)) => {
            let (b, m) = loaded?;
            let leader = tokio::task::spawn_blocking(move || TpLeader::new(b, &m, group, workers).map(|l| (l, m))).await??;
            (Box::new(leader.0) as Box<dyn llm_core::backend::LlmBackend>, leader.1)
        }
        _ => loaded?,
    };
    info!(
        "Weights loaded successfully. arch: {} | hidden: {} | layers: {}",
        meta.arch, meta.hidden_dim, meta.n_layers
    );

    // Initialize the serving engine
    let blocks = match args.context {
        Some(tokens) => tokens.div_ceil(backend.kv_cache_config().block_size.max(1)),
        None => args.block_pool_size,
    };
    let (tokenizer, tokenizer_path) = tokenizer
        .join()
        .map_err(|_| anyhow::anyhow!("the tokenizer loader stopped unexpectedly"))??;
    info!("Tokenizer loaded successfully from {}.", tokenizer_path.display());
    let draft = llm_cli::draft::load(&args.draft, path, &tokenizer, backend.supports_rewind(), blocks, gpu_id)?;
    let tokenizer = Arc::new(tokenizer);
    let engine = Arc::new(ServingEngine::with_draft(backend, blocks, draft));
    engine.set_max_waiting(args.max_waiting);
    let model_name = path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("llama-model")
        .to_string();
    engine.reserve_name(&model_name)?;
    if !args.lora_dir.is_empty() {
        engine.enable_adapter_serving();
    }
    for spec in &args.lora {
        let (name, p) = spec
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("--lora expects NAME=PATH, got {spec:?}"))?;
        let (name, p, eng) = (name.to_string(), std::path::PathBuf::from(p), Arc::clone(&engine));
        let shown = p.display().to_string();
        let n2 = name.clone();
        tokio::task::spawn_blocking(move || eng.load_named_adapter(&n2, p))
            .await?
            .map_err(|e| anyhow::anyhow!("--lora {name}={shown}: {e:#}"))?;
        info!("Adapter {name} loaded from {shown}");
    }
    for spec in &args.blend {
        let (name, parts) = parse_blend(spec)?;
        let eng = Arc::clone(&engine);
        tokio::task::spawn_blocking(move || eng.define_blend(&name, &parts)).await?.map_err(|e| anyhow::anyhow!("--blend {spec}: {e:#}"))?;
        info!("Blend {spec} is ready");
    }

    let engine_for_shutdown = Arc::clone(&engine);
    let state = Arc::new(AppState {
        engine,
        model_name,
        tokenizer,
        meta: Arc::new(meta),
        max_tokens_limit: args.max_tokens_limit,
    });

    let app = create_router_with_config(
        state,
        ServerConfig {
            max_body_bytes: args.max_body_bytes,
            api_key,
            request_timeout_secs: args.request_timeout_secs,
            lora_dir: args.lora_dir.clone(),
            sampling: llm_cli::models::Sampling::of(path),
        },
    );

    info!("Server listening on http://{} (endpoints: /health, /ready, /metrics, /v1/models, /v1/chat/completions)", addr);
    info!("Dashboard: http://{}/dashboard", addr);

    let listener = tokio::net::TcpListener::bind(addr).await.map_err(|e| {
        anyhow::anyhow!("failed to bind {}: {} (is the port already in use?)", addr, e)
    })?;

    let asked_to_stop = Arc::new(tokio::sync::Notify::new());
    let asked = Arc::clone(&asked_to_stop);
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        shutdown_signal().await;
        info!("shutting down: running requests get {} s to finish", DRAIN.as_secs());
        asked.notify_one();
    });
    tokio::select! {
        ended = server => ended?,
        // A client that stopped reading must not keep the process alive.
        () = async {
            asked_to_stop.notified().await;
            tokio::select! {
                () = tokio::time::sleep(DRAIN) => {}
                () = shutdown_signal() => {}
            }
        } => tracing::warn!("stopped with requests still running"),
    }

    engine_for_shutdown.shutdown();
    info!("Server and engine thread shut down cleanly.");
    Ok(())
}

/// How long running requests may take after the signal to stop.
const DRAIN: std::time::Duration = std::time::Duration::from_secs(30);

/// Resolves once Ctrl-C (or, on Unix, SIGTERM) is received, letting
/// `axum::serve`'s graceful shutdown drain in-flight requests instead of
/// killing the process mid-request.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::error!("failed to install SIGTERM handler: {}", e);
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use super::parse_blend;

    #[test]
    fn blends_are_written_as_name_and_weights() {
        let want = ("mix".to_string(), vec![("a.b".to_string(), 0.7), ("c".to_string(), -0.3)]);
        assert_eq!(parse_blend("mix=a.b:0.7, c:-0.3").ok(), Some(want));
        for bad in ["mix", "mix=", "mix=a", "mix=a:x", "mix=a:1,"] {
            assert!(parse_blend(bad).is_err(), "{bad}");
        }
    }
}
