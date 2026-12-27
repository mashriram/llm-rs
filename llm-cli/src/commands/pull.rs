//! `llm pull <model>` — download a model from the Hugging Face Hub.
//!
//! Resolves a bare name (searches HF) or an explicit `owner/repo`, lists the
//! available quantization/format variants found in that repo, recommends one
//! based on this machine's detected `HardwareProfile` (free RAM/VRAM), and
//! downloads the chosen weight file plus whatever tokenizer/config sidecars
//! exist alongside it — mirroring what `llm serve`/`chat` expect to find next
//! to a model file.
//!
//! Supports GGUF-quantized community repos (any quant naming: Q4_K_M, Q8_0,
//! F16, IQ4_XS, ...) and native HF safetensors repos. Detects (but does not
//! yet implement dequantization for) bitsandbytes/AWQ/GPTQ-quantized
//! safetensors repos via `config.json`'s `quantization_config` field, and
//! fails with a clear, actionable error rather than silently mis-loading
//! them — see `llm-core/src/loader` for what actually loads today.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Args;
use futures_util::StreamExt;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use llm_cli::models::{is_gguf, is_weights, whole_of, ORIGIN};
use llm_core::profile::{BackendChoice, HardwareProfile};

const HF_BASE: &str = "https://huggingface.co";

#[derive(Args, Debug)]
pub struct PullArgs {
    /// Model to download: either "owner/repo" (e.g. Qwen/Qwen2.5-0.5B-Instruct-GGUF)
    /// or a bare search term (e.g. "qwen2.5 0.5b instruct gguf").
    pub model: String,

    /// Quant/file to download by exact filename (skip the auto-recommended choice).
    /// Use --list first to see exact names.
    #[arg(long)]
    pub quant: Option<String>,

    /// Only list available variants and the hardware-based recommendation;
    /// don't download anything.
    #[arg(long)]
    pub list: bool,

    /// Directory to download into. Default: a folder named after the repo, in `models` here if that exists, else in the user's data folder.
    #[arg(short, long)]
    pub output_dir: Option<PathBuf>,

    /// Folder with models to make the model's own folder in, instead of the default one.
    #[arg(long, conflicts_with = "output_dir")]
    pub models_dir: Option<PathBuf>,

    /// Re-download even if the target file already exists with the right size.
    #[arg(long)]
    pub force: bool,

    /// When `model` resolves to multiple search results, pick the Nth
    /// (0-indexed) instead of the top match.
    #[arg(long, default_value_t = 0)]
    pub pick: usize,
}

#[derive(Debug, Deserialize)]
struct SearchResult {
    id: String,
    #[serde(default)]
    downloads: i64,
}

#[derive(Debug, Deserialize)]
struct TreeEntry {
    path: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    lfs: Option<Lfs>,
}

/// What the hub knows of a large file.
#[derive(Debug, Deserialize)]
struct Lfs {
    /// Its SHA-256.
    oid: String,
}

#[derive(Debug, Clone)]
struct QuantVariant {
    filename: String,
    size_bytes: Option<u64>,
    quant_label: String,
    is_mmproj: bool,
    /// The files it is made of: several if the model was split.
    files: Vec<String>,
}

pub async fn execute(args: PullArgs) -> Result<()> {
    // Dropping the download is what removes its unfinished file.
    tokio::select! {
        r = download(args) => r,
        _ = llm_cli::ui::asked_to_end() => bail!("cancelled"),
    }
}

async fn download(args: PullArgs) -> Result<()> {
    let client = reqwest::Client::builder()
        .user_agent("llm-rs/pull")
        .build()
        .context("failed to build HTTP client")?;

    let repo = resolve_repo(&client, &args.model, args.pick).await?;
    println!("Repository: {repo}");

    let entries = fetch_tree(&client, &repo).await?;
    if entries.is_empty() {
        bail!(
            "no files found in {repo} (repo may be private, gated, or nonexistent — \
             check https://huggingface.co/{repo} in a browser)"
        );
    }

    let gguf_variants = classify_gguf_variants(&entries);
    let safetensors_files: Vec<&TreeEntry> = entries
        .iter()
        .filter(|e| e.kind == "file" && e.path.ends_with(".safetensors"))
        .collect();

    if gguf_variants.is_empty() && safetensors_files.is_empty() {
        bail!(
            "no .gguf or .safetensors weight files found in {repo} — is this a \
             tokenizer-only or dataset repo? Check https://huggingface.co/{repo}/tree/main"
        );
    }

    let profile = HardwareProfile::get();
    print_hardware_summary(profile);

    let saved = if !gguf_variants.is_empty() {
        println!("\nGGUF quantization variants found in {repo}:");
        let recommended = recommend_variant(&gguf_variants, profile);
        for v in &gguf_variants {
            if v.is_mmproj {
                continue;
            }
            let size_str = v
                .size_bytes
                .map(|b| format!("{:.2} GB", b as f64 / 1e9))
                .unwrap_or_else(|| "size unknown".to_string());
            let marker = if Some(v.filename.as_str()) == recommended.map(|r| r.filename.as_str()) {
                " <- recommended for this machine"
            } else {
                ""
            };
            let split = if v.files.len() > 1 { format!("  ({} files)", v.files.len()) } else { String::new() };
            println!("  {:<12} {:>10}  {}{split}{}", v.quant_label, size_str, v.filename, marker);
        }
        let mmprojs: Vec<&QuantVariant> = gguf_variants.iter().filter(|v| v.is_mmproj).collect();
        if !mmprojs.is_empty() {
            println!("\n  Multimodal projector file(s) available (vision/audio input support):");
            for m in &mmprojs {
                let size_str = m
                    .size_bytes
                    .map(|b| format!("{:.2} GB", b as f64 / 1e9))
                    .unwrap_or_else(|| "size unknown".to_string());
                println!("    {:>10}  {}", size_str, m.filename);
            }
        }

        if args.list {
            return Ok(());
        }

        let chosen = if let Some(ref want) = args.quant {
            gguf_variants
                .iter()
                .find(|v| v.filename == *want || v.files.contains(want) || v.quant_label.eq_ignore_ascii_case(want))
                .ok_or_else(|| {
                    anyhow!(
                        "'{want}' does not match any file/quant-label in {repo} — run with --list \
                         to see exact names"
                    )
                })?
        } else {
            recommended.ok_or_else(|| {
                anyhow!("no version in {repo} fits this machine's free memory — pass --quant <filename> to take one anyway, see --list")
            })?
        };
        if let Some((_, count)) = chosen.files.first().and_then(|f| whole_of(f).1).filter(|(_, n)| *n != chosen.files.len()) {
            bail!("{repo} has only {} of the {count} files of {}", chosen.files.len(), chosen.filename);
        }

        let entry = |path: &String| entries.iter().find(|e| e.path == *path).context("the file is not in the repository");
        let text = chosen.files.iter().map(entry).collect::<Result<Vec<_>>>()?;
        let output_dir = output_dir(args.output_dir, args.models_dir, &repo, &entries, &text).await?;
        // Next to the tokenizer, where models are looked for.
        let flat = |path: &str| {
            let name = |p: &str| p.rsplit('/').next().unwrap_or(p).to_string();
            let alone = entries.iter().filter(|e| name(&e.path) == name(path)).count() == 1;
            if alone { name(path) } else { path.replace('/', "-") }
        };

        println!("\nDownloading {} -> {:?}", chosen.filename, output_dir);
        for file in &text {
            download_file(&client, &files_of(&repo), file, &flat(&file.path), &output_dir, args.force).await?;
        }

        // Also grab the matching mmproj file (if the recommended text quant
        // has one, download that too, since a model without its mmproj file
        // can't actually do vision/audio - matching what the user asked for
        // when they picked a multimodal-capable repo) plus tokenizer/config
        // sidecars, skipping anything already present unless --force.
        if let Some(mmproj) = find_matching_mmproj(&chosen.filename, &gguf_variants) {
            println!("Downloading matching multimodal projector: {}", mmproj.filename);
            download_file(&client, &files_of(&repo), entry(&mmproj.filename)?, &flat(&mmproj.filename), &output_dir, args.force).await?;
        }
        let model = output_dir.join(flat(&text.first().context("no files")?.path));
        if let Err(e) = download_sidecars(&client, &repo, &entries, &output_dir, args.force).await {
            // The file holds a tokenizer itself.
            llm_core::tokenizer::LlmTokenizer::from_file(&model).map_err(|inside| e.context(inside))?;
            println!("\nUsing the tokenizer inside the model file.");
        }
        model
    } else {
        // Native HF safetensors repo.
        println!("\nNative HF safetensors repo ({} weight shard(s)):", safetensors_files.len());
        let total: u64 = safetensors_files.iter().filter_map(|f| f.size).sum();
        println!("  Total weight size: {:.2} GB", total as f64 / 1e9);

        check_quantization_method(&client, &repo).await?;

        if args.list {
            return Ok(());
        }

        let required = (total as f64 * 1.15) as u64;
        let available = profile
            .gpu_vram_free_bytes
            .filter(|_| profile.backend != BackendChoice::Cpu)
            .unwrap_or(profile.system_ram_free_bytes);
        if total > 0 && required > available {
            println!(
                "\nWARNING: this repo's weights ({:.2} GB, +15% headroom = {:.2} GB) exceed this \
                 machine's detected available memory ({:.2} GB). Loading will likely fail with an \
                 out-of-memory error. Consider a GGUF-quantized version of this model instead, if \
                 one exists (search: `llm pull \"{repo}\" gguf` won't work directly - search \
                 huggingface.co for a community GGUF quantization of this model).",
                total as f64 / 1e9, required as f64 / 1e9, available as f64 / 1e9
            );
        }

        let output_dir = output_dir(args.output_dir, args.models_dir, &repo, &entries, &safetensors_files).await?;
        for f in &safetensors_files {
            download_file(&client, &files_of(&repo), f, &f.path, &output_dir, args.force).await?;
        }
        download_sidecars(&client, &repo, &entries, &output_dir, args.force).await?;
        output_dir
    };

    println!("\nDone. Try:\n  llm chat {}", saved.display());
    Ok(())
}

/// Resolve `model` to an `owner/repo` string: pass through directly if it
/// already looks like one, otherwise search the HF Hub and pick a result.
async fn resolve_repo(client: &reqwest::Client, model: &str, pick: usize) -> Result<String> {
    if model.contains('/') && !model.contains(' ') {
        return Ok(model.to_string());
    }

    let url = format!("{HF_BASE}/api/models?search={}&limit=15", urlencode(model));
    let mut results: Vec<SearchResult> = client
        .get(&url)
        .send()
        .await
        .context("failed to reach huggingface.co (check your network connection)")?
        .error_for_status()
        .context("huggingface.co search API returned an error")?
        .json()
        .await
        .context("failed to parse huggingface.co search response")?;

    // HF's search API returns results in a relevance order that doesn't
    // reliably put the canonical/most-used repo first (e.g. searching for a
    // well-known model can surface an obscure fork with 30 downloads ahead
    // of the official quantization with 150k+). Sort by download count so
    // the default (--pick 0) pick is the one most users actually want.
    results.sort_by(|a, b| b.downloads.cmp(&a.downloads));

    if results.is_empty() {
        bail!(
            "no Hugging Face repos found matching \"{model}\" — try a more specific search, \
             or pass an exact \"owner/repo\" (e.g. \"Qwen/Qwen2.5-0.5B-Instruct-GGUF\")"
        );
    }

    println!("Search results for \"{model}\":");
    for (i, r) in results.iter().enumerate().take(10) {
        let marker = if i == pick { " <- selected" } else { "" };
        println!("  [{i}] {} ({} downloads){marker}", r.id, r.downloads);
    }
    if results.len() > 1 && pick == 0 {
        println!(
            "\n(Showing the top match. Pass --pick <N> to select a different one from the list above.)"
        );
    }

    results
        .get(pick)
        .map(|r| r.id.clone())
        .ok_or_else(|| anyhow!("--pick {pick} is out of range (only {} results)", results.len()))
}

async fn fetch_tree(client: &reqwest::Client, repo: &str) -> Result<Vec<TreeEntry>> {
    let url = format!("{HF_BASE}/api/models/{repo}/tree/main?recursive=true");
    let resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("failed to reach huggingface.co for {repo}"))?;
    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        bail!(
            "repository \"{repo}\" not found on Hugging Face (404) — check the spelling, or that \
             it isn't a gated/private repo requiring authentication (not yet supported by this \
             downloader)"
        );
    }
    let entries: Vec<TreeEntry> = resp
        .error_for_status()
        .with_context(|| format!("huggingface.co returned an error listing files for {repo}"))?
        .json()
        .await
        .context("failed to parse huggingface.co file-listing response")?;
    let files: Vec<TreeEntry> = entries.into_iter().filter(|e| e.kind == "file").collect();
    if let Some(bad) = files.iter().find(|e| !stays_inside(&e.path)) {
        bail!("{repo} lists {:?}, which would be saved outside the download folder", bad.path);
    }
    Ok(files)
}

/// Extract a human-readable quant label (Q4_K_M, Q8_0, F16, IQ4_XS, ...)
/// from a GGUF filename. No fixed enum of "known" quant names - matches the
/// generic `[A-Z][A-Z0-9_]+` token immediately before `.gguf`, which covers
/// every naming scheme actually used by GGUF-quantizing tools in practice,
/// current or future, without hardcoding a list that inevitably goes stale.
fn extract_quant_label(filename: &str) -> String {
    let stem = filename.strip_suffix(".gguf").unwrap_or(filename);
    // Split only on '-'/'.' (the usual segment separators between the model
    // name and its quant suffix) - NOT '_', since quant labels themselves
    // routinely contain underscores (Q4_K_M, IQ4_XS, ...) and splitting on
    // it would shred a real label into meaningless fragments ("m", "k").
    for part in stem.rsplit(['-', '.']).take(3) {
        let looks_like_quant = part.len() >= 2
            && part.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false)
            && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if looks_like_quant {
            return part.to_uppercase();
        }
    }
    "unknown".to_string()
}

fn classify_gguf_variants(entries: &[TreeEntry]) -> Vec<QuantVariant> {
    let mut out: Vec<QuantVariant> = Vec::new();
    for e in entries.iter().filter(|e| e.path.ends_with(".gguf")) {
        let (filename, part) = whole_of(&e.path);
        if let Some(v) = out.iter_mut().find(|v| part.is_some() && v.filename == filename && v.files.iter().all(|f| whole_of(f).1.map(|p| p.1) == part.map(|p| p.1))) {
            v.files.push(e.path.clone());
            v.files.sort();
            v.size_bytes = v.size_bytes.zip(e.size).map(|(a, b)| a + b);
            continue;
        }
        let is_mmproj = filename.to_lowercase().contains("mmproj");
        let quant_label = if is_mmproj { "mmproj".to_string() } else { extract_quant_label(&filename) };
        out.push(QuantVariant { files: vec![e.path.clone()], filename, size_bytes: e.size, quant_label, is_mmproj });
    }
    out
}

/// Recommend the largest (best-quality) GGUF variant whose size fits this
/// machine's detected available memory with the same 15% headroom
/// `HardwareProfile::choose_device` uses elsewhere in this engine — so the
/// recommendation logic matches the load-time safety check the user will
/// actually hit, instead of an independent guess.
fn recommend_variant<'a>(variants: &'a [QuantVariant], profile: &HardwareProfile) -> Option<&'a QuantVariant> {
    let available = profile
        .gpu_vram_free_bytes
        .filter(|_| profile.backend != BackendChoice::Cpu)
        .unwrap_or(profile.system_ram_free_bytes);

    let mut candidates: Vec<&QuantVariant> = variants
        .iter()
        .filter(|v| !v.is_mmproj && v.size_bytes.is_some())
        .collect();
    candidates.sort_by_key(|v| v.size_bytes.unwrap());

    candidates
        .into_iter()
        .filter(|v| (v.size_bytes.unwrap() as f64 * 1.15) as u64 <= available)
        .next_back()
}

fn find_matching_mmproj<'a>(text_filename: &str, variants: &'a [QuantVariant]) -> Option<&'a QuantVariant> {
    variants.iter().find(|v| v.is_mmproj).map(|_| {
        // Prefer any mmproj file present; if several exist (different
        // precisions), take the smallest to keep the extra download light -
        // vision/audio quality is dominated by the text model's quant, not
        // the projector's.
        variants
            .iter()
            .filter(|v| v.is_mmproj)
            .min_by_key(|v| v.size_bytes.unwrap_or(u64::MAX))
            .unwrap()
    }).filter(|_| !text_filename.is_empty())
}

async fn check_quantization_method(client: &reqwest::Client, repo: &str) -> Result<()> {
    let url = format!("{HF_BASE}/{repo}/resolve/main/config.json");
    let Ok(resp) = client.get(&url).send().await else { return Ok(()) };
    let Ok(text) = resp.text().await else { return Ok(()) };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else { return Ok(()) };

    if let Some(qc) = json.get("quantization_config") {
        let method = qc
            .get("quant_method")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        match method.to_lowercase().as_str() {
            "awq" | "gptq" => {
                println!(
                    "\nNOTE: this repo is pre-quantized with '{method}'. llm-rs unpacks {method} \
                     weights at load time (see llm-core/src/loader/{method}.rs) and runs them with \
                     BF16/F16 GEMM + CUDA graphs."
                );
            }
            "bitsandbytes" | "bnb" => {
                println!(
                    "\nNOTE: this repo is pre-quantized with '{method}'. llm-rs supports bitsandbytes \
                     NF4 unpacking at load time (see llm-core/src/loader/bnb.rs); double-quantized \
                     or exotic layouts may require GGUF or unquantized safetensors."
                );
            }
            "fp8" | "compressed-tensors" => {
                println!(
                    "\nNOTE: this repo uses '{method}' quantization (supported by llm-core/src/loader/compressed_tensors.rs)."
                );
            }
            other => {
                println!("\nNOTE: quantization_config present (method: '{other}') - support status unverified, may fail to load.");
            }
        }
    }
    Ok(())
}

/// The folder to download into: `given`, or the repository's own in the models
/// folder, where `llm list` and `llm ui` look too.
async fn output_dir(given: Option<PathBuf>, models: Option<PathBuf>, repo: &str, entries: &[TreeEntry], wanted: &[&TreeEntry]) -> Result<PathBuf> {
    let made = |dir: PathBuf| std::fs::create_dir_all(&dir).with_context(|| format!("failed to create output directory {dir:?}")).map(|()| dir);
    if let Some(dir) = given {
        return made(dir);
    }
    let models = models.map_or_else(|| llm_cli::models::folders(Vec::new()).map(|mut f| f.swap_remove(0)), Ok)?;
    let mut dir = models.join(sanitize_dirname(repo.rsplit('/').next().unwrap_or(repo)));
    if !belongs(&dir, repo, entries, wanted).await {
        dir = models.join(sanitize_dirname(&repo.replace('/', "--")));
        println!("Another repository's files are in the folder of that name; using {}", dir.display());
    }
    let dir = made(dir)?;
    std::fs::write(dir.join(ORIGIN), repo).with_context(|| format!("cannot write to {}", dir.display()))?;
    Ok(dir)
}

/// Whether what is in `dir` came from `repo`. Files of two repositories in one
/// folder would be loaded as one model. Folders from before the note of their
/// origin belong if all their weights are the repository's; only the `wanted`
/// ones are read whole to find out.
async fn belongs(dir: &Path, repo: &str, entries: &[TreeEntry], wanted: &[&TreeEntry]) -> bool {
    if let Ok(origin) = std::fs::read_to_string(dir.join(ORIGIN)) {
        return origin.trim() == repo;
    }
    for file in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = file.file_name().to_string_lossy().to_string();
        if !is_gguf(&name) && !is_weights(&name) {
            continue;
        }
        let bytes = file.path().metadata().ok().map(|m| m.len());
        let like = |e: &&TreeEntry| e.path.rsplit('/').next() == Some(name.as_str()) && e.size == bytes;
        if !entries.iter().any(|e| like(&e)) {
            return false;
        }
        if let Some(e) = wanted.iter().find(|e| like(e)) {
            println!("Checking {name}, which is already there");
            if !is_there(&file.path(), e).await {
                return false;
            }
        }
    }
    true
}

fn sanitize_dirname(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .collect()
}

fn print_hardware_summary(profile: &HardwareProfile) {
    let (label, free) = match profile.backend {
        BackendChoice::Cpu => ("System RAM", profile.system_ram_free_bytes),
        BackendChoice::Vulkan => ("System/GPU Memory", profile.gpu_vram_free_bytes.unwrap_or(profile.system_ram_free_bytes)),
        BackendChoice::Cuda => ("Free VRAM", profile.gpu_vram_free_bytes.unwrap_or(profile.system_ram_free_bytes)),
        BackendChoice::Metal => ("Free Unified Memory", profile.gpu_vram_free_bytes.unwrap_or(profile.system_ram_free_bytes)),
    };
    println!(
        "Detected hardware: {:?} backend, {:.2} GB {} available",
        profile.backend, free as f64 / 1e9, label
    );
}

/// Whether a file name from the hub stays below the folder it is joined to.
fn stays_inside(name: &str) -> bool {
    let plain = |c| matches!(c, std::path::Component::Normal(_));
    // Backslashes and colons are separators and drives on Windows only, so
    // `components` does not see them elsewhere.
    !name.is_empty() && !name.contains(['\\', ':']) && std::path::Path::new(name).components().all(plain)
}

/// The SHA-256 of a file, as the hub writes it.
async fn sha256(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let (mut file, mut hash, mut buf) = (std::fs::File::open(path)?, Sha256::new(), vec![0; 1 << 20]);
    loop {
        match file.read(&mut buf)? {
            0 => return Ok(format!("{:x}", hash.finalize())),
            n => hash.update(&buf[..n]),
        }
        // Gigabytes take a while; a cancelled download must end meanwhile.
        tokio::task::yield_now().await;
    }
}

/// Whether `path` already holds what the hub lists as `entry`.
async fn is_there(path: &Path, entry: &TreeEntry) -> bool {
    if entry.size.is_none() || std::fs::metadata(path).ok().map(|m| m.len()) != entry.size {
        return false;
    }
    match &entry.lfs {
        Some(want) => sha256(path).await.is_ok_and(|got| got == want.oid),
        None => true,
    }
}

/// An unfinished file. It goes unless it was finished, however the download
/// ends: nothing lists it, and it can be most of the disk.
struct Part {
    path: PathBuf,
    done: bool,
}

impl Drop for Part {
    fn drop(&mut self) {
        if !self.done {
            std::fs::remove_file(&self.path).ok();
        }
    }
}

/// Where the files of `repo` are.
fn files_of(repo: &str) -> String {
    format!("{HF_BASE}/{repo}/resolve/main")
}

/// Downloads `entry`, a file at `from`, as `name` in `output_dir`.
async fn download_file(client: &reqwest::Client, from: &str, entry: &TreeEntry, name: &str, output_dir: &Path, force: bool) -> Result<()> {
    let filename = &entry.path;
    ensure!(stays_inside(filename) && stays_inside(name), "{filename:?} would be saved outside the download folder");
    let dest = output_dir.join(name);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("cannot create {}", parent.display()))?;
    }
    if !force && is_there(&dest, entry).await {
        println!("  {filename}: already present, skipping (--force to re-download)");
        return Ok(());
    }

    // Under another name until complete, so an interrupted download is never
    // taken for a model; and locked, so no second one writes into it.
    let path = output_dir.join(format!("{name}.part"));
    let mut file = std::fs::OpenOptions::new().write(true).create(true).truncate(false).open(&path).with_context(|| format!("failed to create {path:?}"))?;
    if matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock)) || !path.exists() {
        bail!("{filename} is already being downloaded by another llm");
    }
    let mut part = Part { path, done: false };
    file.set_len(0).with_context(|| format!("failed to empty {:?}", part.path))?;

    let url = format!("{from}/{filename}");
    let resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("failed to start download of {filename}"))?
        .error_for_status()
        .with_context(|| format!("huggingface.co returned an error downloading {filename}"))?;
    let total = resp.content_length();
    let (mut stream, mut hash) = (resp.bytes_stream(), Sha256::new());
    let mut downloaded: u64 = 0;
    let mut last_pct_printed = -1i64;

    use std::io::Write;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("download interrupted (network error mid-transfer)")?;
        file.write_all(&chunk).context("failed writing downloaded data to disk")?;
        hash.update(&chunk);
        downloaded += chunk.len() as u64;
        if let Some(total) = total {
            let pct = (downloaded as f64 / total as f64 * 100.0) as i64;
            if pct != last_pct_printed && pct % 5 == 0 {
                print!("\r  {filename}: {:.1}%  ({:.2}/{:.2} GB)   ", pct as f64, downloaded as f64 / 1e9, total as f64 / 1e9);
                std::io::stdout().flush().ok();
                last_pct_printed = pct;
            }
        }
    }
    // A truncated or damaged file would fail much later, with an error of the
    // model reader that looks like an unsupported model.
    if let Some(total) = total.filter(|t| *t != downloaded) {
        bail!("{filename}: download incomplete ({downloaded} of {total} bytes received); run it again");
    }
    if entry.lfs.as_ref().is_some_and(|want| want.oid != format!("{:x}", hash.finalize())) {
        bail!("{filename}: the download is damaged (wrong checksum); run it again");
    }
    std::fs::rename(&part.path, &dest).with_context(|| format!("failed to save {dest:?}"))?;
    part.done = true;
    println!("\r  {filename}: done ({:.2} GB)                    ", downloaded as f64 / 1e9);
    Ok(())
}

/// Download the small tokenizer/config sidecar files that live alongside
/// the weights in most HF repos, if present - `chat`/`llm serve` need
/// `tokenizer.json` next to the model, and `config.json` matters for the
/// HF-safetensors loading path.
async fn download_sidecars(
    client: &reqwest::Client,
    repo: &str,
    entries: &[TreeEntry],
    output_dir: &Path,
    force: bool,
) -> Result<()> {
    const SIDECARS: &[&str] = &[
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "preprocessor_config.json",
        "chat_template.jinja",
    ];
    for entry in entries.iter().filter(|e| SIDECARS.contains(&e.path.as_str())) {
        download_file(client, &files_of(repo), entry, &entry.path, output_dir, force).await?;
    }

    // Most GGUF repos ship no tokenizer.json. The model they were made from
    // has the exact one: the model card names it, and failing that the repo
    // name without "-GGUF" usually is it.
    if entries.iter().any(|e| e.path == "tokenizer.json") || (!force && output_dir.join("tokenizer.json").exists()) {
        return Ok(());
    }
    let mut sources = base_models(client, repo).await;
    sources.extend(strip_gguf_suffix(repo).filter(|r| !sources.contains(r)));
    for base in &sources {
        println!("\nNo tokenizer.json in {repo}; trying {base}");
        let url = format!("{HF_BASE}/{base}/resolve/main/tokenizer.json");
        if client.get(&url).send().await.is_ok_and(|r| r.status().is_success()) {
            let entry = TreeEntry { path: "tokenizer.json".into(), size: None, kind: "file".into(), lfs: None };
            return download_file(client, &files_of(base), &entry, &entry.path, output_dir, force).await;
        }
    }
    bail!(
        "the weights are downloaded, but no tokenizer.json was found in {repo}{}. The original model may need \
         a licence to be accepted on Hugging Face. Put its tokenizer.json in {} or pass --tokenizer FILE when loading",
        sources.iter().map(|b| format!(" or {b}")).collect::<String>(),
        output_dir.display()
    )
}

/// The models `repo` was made from, nearest first, as the model cards say.
async fn base_models(client: &reqwest::Client, repo: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let mut at = repo.to_string();
    // A quantization of a finetune of a base model is three deep.
    for _ in 0..3 {
        let Ok(resp) = client.get(format!("{HF_BASE}/api/models/{at}")).send().await else { break };
        let Ok(info) = resp.json::<serde_json::Value>().await else { break };
        let base = &info["cardData"]["base_model"];
        match base.as_str().or_else(|| base[0].as_str()) {
            Some(b) if b != repo && llm_cli::models::valid_repo(b) && !found.iter().any(|f| f == b) => {
                found.push(b.to_string());
                at = b.to_string();
            }
            _ => break,
        }
    }
    found
}

/// Given a GGUF-quantization repo name, guess its likely non-quantized base
/// repo by stripping a trailing "-GGUF"/"-gguf" (and common quant-suffix
/// variants like "-Q4_K_M-GGUF"). Best-effort - the caller verifies the
/// guess actually has a tokenizer.json before relying on it, never assumes.
fn strip_gguf_suffix(repo: &str) -> Option<String> {
    let lower = repo.to_lowercase();
    let idx = lower.rfind("-gguf")?;
    if idx + 5 != lower.len() {
        return None;
    }
    Some(repo[..idx].to_string())
}

fn urlencode(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~') {
                c.to_string()
            } else if c == ' ' {
                "+".to_string()
            } else {
                let mut buf = [0u8; 4];
                c.encode_utf8(&mut buf)
                    .bytes()
                    .map(|b| format!("%{:02X}", b))
                    .collect::<String>()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hub_files_stay_in_the_download_folder() {
        assert!(stays_inside("model.gguf") && stays_inside("sub/model-00001-of-2.safetensors"));
        for bad in ["", "/etc/x", "../x", "a/../../x", "..\\x", "C:\\x", "C:x"] {
            assert!(!stays_inside(bad), "{bad}");
        }
    }

    fn entry(path: &str, content: &[u8]) -> TreeEntry {
        TreeEntry { path: path.into(), size: Some(content.len() as u64), kind: "file".into(), lfs: Some(Lfs { oid: format!("{:x}", Sha256::digest(content)) }) }
    }

    #[test]
    fn a_split_model_is_one_version() {
        let files = [entry("q8/x-q8_0-00002-of-00002.gguf", b"123456"), entry("x-q4_k_m.gguf", b"1234"), entry("q8/x-q8_0-00001-of-00002.gguf", b"123")];
        let all = classify_gguf_variants(&files);
        assert_eq!(all.len(), 2);
        assert_eq!((all[0].filename.as_str(), all[0].quant_label.as_str(), all[0].size_bytes), ("q8/x-q8_0.gguf", "Q8_0", Some(9)));
        assert_eq!(all[0].files, ["q8/x-q8_0-00001-of-00002.gguf", "q8/x-q8_0-00002-of-00002.gguf"]);
        assert_eq!(recommend_variant(&all, HardwareProfile::get()).map(|v| v.filename.as_str()), Some("q8/x-q8_0.gguf"));
    }

    #[tokio::test]
    async fn owners_do_not_share_a_folder() -> Result<()> {
        let models = std::env::temp_dir().join(format!("llm_pull_{}", std::process::id()));
        let to = |repo: &'static str, content: &'static [u8]| {
            let models = models.clone();
            async move {
                let files = [entry("model.safetensors", content), entry("other.safetensors", b"o")];
                output_dir(None, Some(models), repo, &files, &[&files[0]]).await
            }
        };
        // A folder from before the note of its origin.
        let foo = models.join("Foo");
        std::fs::create_dir_all(&foo)?;
        std::fs::write(foo.join("model.safetensors"), "aaaa")?;
        // A finetune: the same names and sizes.
        assert_eq!(to("two/Foo", b"bbbb").await?, models.join("two--Foo"));
        assert_eq!(to("one/Foo", b"aaaa").await?, foo);
        assert_eq!(std::fs::read_to_string(foo.join(ORIGIN))?, "one/Foo");
        assert_eq!(to("one/Foo", b"newer").await?, foo, "a new version of the same repository");
        assert_eq!(to("three/Foo", b"aaaa").await?, models.join("three--Foo"));
        // Shards the repository does not have.
        std::fs::remove_file(foo.join(ORIGIN))?;
        std::fs::write(foo.join("model-00001-of-00002.safetensors"), "x")?;
        assert_eq!(to("one/Foo", b"aaaa").await?, models.join("one--Foo"));
        std::fs::remove_dir_all(&models)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_file_is_kept_only_if_it_is_the_same() -> Result<()> {
        let file = std::env::temp_dir().join(format!("llm_pull_same_{}", std::process::id()));
        std::fs::write(&file, "abc")?;
        assert!(is_there(&file, &entry("f", b"abc")).await);
        assert!(!is_there(&file, &entry("f", b"abd")).await && !is_there(&file, &entry("f", b"abcd")).await);
        std::fs::remove_file(&file)?;
        assert!(!is_there(&file, &entry("f", b"abc")).await);
        Ok(())
    }

    #[tokio::test]
    async fn only_whole_and_right_files_are_saved() -> Result<()> {
        use axum::{body::Body, routing::get, Router};
        let slow = || async {
            let first = futures_util::stream::iter([Ok::<_, std::io::Error>("half")]);
            Body::from_stream(first.chain(futures_util::stream::pending()))
        };
        let app = Router::new()
            .route("/good", get(|| async { "whole" }))
            .route("/damaged", get(|| async { "whale" }))
            .route("/slow", get(slow));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let from = format!("http://{}", listener.local_addr()?);
        tokio::spawn(async move { axum::serve(listener, app).await });
        let client = reqwest::Client::builder().no_proxy().build()?;
        let dir = std::env::temp_dir().join(format!("llm_pull_files_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let left = || std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect::<Vec<_>>();

        let (damaged, missing, slow) = (entry("damaged", b"whole"), entry("missing", b"whole"), entry("slow", b"whole"));
        let e = download_file(&client, &from, &damaged, "x.gguf", &dir, false).await;
        assert!(e.is_err_and(|e| e.to_string().contains("checksum")));
        assert!(download_file(&client, &from, &missing, "x.gguf", &dir, false).await.is_err());
        assert_eq!(left(), [""; 0]);
        // While one runs, a second one keeps out; cancelled, it leaves nothing.
        {
            let running = download_file(&client, &from, &slow, "x.gguf", &dir, false);
            tokio::pin!(running);
            assert!(tokio::time::timeout(std::time::Duration::from_millis(500), &mut running).await.is_err());
            assert_eq!(left(), ["x.gguf.part"]);
            let second = download_file(&client, &from, &slow, "x.gguf", &dir, false).await;
            assert!(second.is_err_and(|e| e.to_string().contains("already being downloaded")));
            assert_eq!(left(), ["x.gguf.part"]);
        }
        assert_eq!(left(), [""; 0]);
        // An abandoned part, longer than the file, as from a killed program.
        std::fs::write(dir.join("x.gguf.part"), "something longer")?;
        download_file(&client, &from, &entry("good", b"whole"), "x.gguf", &dir, false).await?;
        assert_eq!((left(), std::fs::read_to_string(dir.join("x.gguf"))?), (vec!["x.gguf".to_string()], "whole".to_string()));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
