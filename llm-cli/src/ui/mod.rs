//! `llm ui`: a local web page to download models, load one, serve it, chat
//! with it and watch it.
//!
//! This process holds no model. Downloads (`llm pull`) and the server
//! (`llm serve`) run as child processes, so a failed load or a crash leaves
//! the page working and its message readable. Requests for the running model
//! (`/v1/*`, `/metrics`, `/dashboard`) are passed on to it. Chats are kept in
//! an SQLite file on this machine.
//!
//! It starts programs, so it listens on this machine only, refuses requests
//! other web sites could make a browser send, and answers only browsers that
//! once opened the address with the key it prints (see `guard`). Without the
//! key, other users of a shared machine could read chats.

mod mcp;
mod store;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use axum::body::Body;
use axum::extract::{Path as UrlPath, Query, Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};

use mcp::Tools;
use store::{Message, Store};

const HUB: &str = "https://huggingface.co";
const LOG_LINES: usize = 200;

type Log = Arc<Mutex<VecDeque<String>>>;

struct Running {
    model: String,
    port: u16,
    child: Child,
    log: Log,
    ready: bool,
}

struct Job {
    id: u64,
    repo: String,
    child: Child,
    log: Log,
    /// `None` while it runs, then whether it succeeded.
    done: Option<bool>,
}

pub struct Ui {
    dirs: Vec<PathBuf>,
    http: reqwest::Client,
    server: Mutex<Option<Running>>,
    jobs: Mutex<Vec<Job>>,
    store: Mutex<Store>,
    tools: Tools,
}

type Shared = Arc<Ui>;

/// An error the page shows, with the status it belongs to.
struct Failure(StatusCode, String);

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

impl From<anyhow::Error> for Failure {
    fn from(e: anyhow::Error) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"))
    }
}

fn refuse(message: impl Into<String>) -> Failure {
    Failure(StatusCode::BAD_REQUEST, message.into())
}

type Answer = Result<Json<Value>, Failure>;

/// Keeps a child's last lines. A carriage return replaces the line before it,
/// as it does in a terminal.
fn follow(mut from: impl AsyncReadExt + Unpin + Send + 'static, log: Log) {
    tokio::spawn(async move {
        let (mut buf, mut line, mut replace) = ([0u8; 4096], Vec::new(), false);
        while let Ok(n @ 1..) = from.read(&mut buf).await {
            for &b in &buf[..n] {
                if b != b'\n' && b != b'\r' {
                    line.push(b);
                    continue;
                }
                let text = String::from_utf8_lossy(&line).trim_end().to_string();
                line.clear();
                if !text.is_empty() {
                    let mut log = log.lock();
                    if replace {
                        log.pop_back();
                    }
                    log.push_back(text);
                    if log.len() > LOG_LINES {
                        log.pop_front();
                    }
                    replace = b == b'\r';
                } else if b == b'\n' {
                    replace = false;
                }
            }
        }
    });
}

fn spawn(args: &[&std::ffi::OsStr], env: &[(&str, &str)]) -> Result<(Child, Log)> {
    let mut child = Command::new(std::env::current_exe()?)
        .args(args)
        .envs(env.iter().copied())
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("cannot start the llm program")?;
    let log = Log::default();
    if let Some(o) = child.stdout.take() {
        follow(o, log.clone());
    }
    if let Some(e) = child.stderr.take() {
        follow(e, log.clone());
    }
    Ok((child, log))
}

#[derive(Serialize)]
struct Model {
    name: String,
    path: PathBuf,
    format: &'static str,
    bytes: u64,
}

/// Models in `dir` and the directories directly inside it: GGUF files, and
/// directories with a `config.json` and safetensors files.
fn models_in(dir: &Path, depth: usize, out: &mut Vec<Model>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let (mut weights, mut has_config) = (0u64, false);
    for path in entries.flatten().map(|e| e.path()) {
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        if path.is_dir() {
            if depth > 0 {
                models_in(&path, depth - 1, out);
            }
            continue;
        }
        let bytes = path.metadata().map_or(0, |m| m.len());
        let lower = name.to_lowercase();
        if lower.ends_with(".gguf") && !lower.contains("mmproj") {
            out.push(Model { name, path, format: "GGUF", bytes });
        } else if lower.ends_with(".safetensors") && !lower.contains(".ir.") {
            weights += bytes;
        } else if name == "config.json" {
            has_config = true;
        }
    }
    if has_config && weights > 0 {
        let name = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        out.push(Model { name, path: dir.to_path_buf(), format: "safetensors", bytes: weights });
    }
}

impl Ui {
    fn models(&self) -> Vec<Model> {
        let mut out = Vec::new();
        for d in &self.dirs {
            models_in(d, 1, &mut out);
        }
        out.sort_by_key(|m| m.name.to_lowercase());
        out
    }

    /// `(state, port)` of the server, without waiting for it.
    fn server_state(&self) -> (&'static str, Option<u16>) {
        match self.server.lock().as_mut() {
            None => ("stopped", None),
            Some(r) => match r.child.try_wait() {
                Ok(None) => (if r.ready { "running" } else { "loading" }, Some(r.port)),
                _ => ("failed", None),
            },
        }
    }
}

async fn state(State(ui): State<Shared>) -> Answer {
    if let ("loading", Some(port)) = ui.server_state() {
        let up = ui.http.get(format!("http://127.0.0.1:{port}/health")).timeout(Duration::from_millis(500)).send().await;
        if up.is_ok_and(|r| r.status().is_success()) {
            if let Some(r) = ui.server.lock().as_mut().filter(|r| r.port == port) {
                r.ready = true;
            }
        }
    }
    let (status, port) = ui.server_state();
    let server = ui.server.lock().as_ref().map(|r| (r.model.clone(), r.log.lock().iter().rev().take(40).rev().cloned().collect::<Vec<_>>()));
    let jobs: Vec<Value> = ui
        .jobs
        .lock()
        .iter_mut()
        .map(|j| {
            if j.done.is_none() {
                j.done = j.child.try_wait().unwrap_or(None).map(|s| s.success());
            }
            let state = match j.done {
                None => "running",
                Some(true) => "done",
                Some(false) => "failed",
            };
            json!({ "id": j.id, "repo": j.repo, "state": state, "log": j.log.lock().iter().rev().take(6).rev().collect::<Vec<_>>() })
        })
        .collect();
    let u = ui.clone();
    let models = tokio::task::spawn_blocking(move || u.models()).await.map_err(|e| anyhow!(e))?;
    let (model, log) = server.unzip();
    Ok(Json(json!({ "server": { "state": status, "port": port, "model": model, "log": log }, "jobs": jobs, "models": models })))
}

#[derive(Deserialize)]
struct Load {
    path: PathBuf,
    #[serde(default)]
    cpu: bool,
    context: Option<u32>,
    tokenizer: Option<String>,
}

async fn load(State(ui): State<Shared>, Json(req): Json<Load>) -> Answer {
    let model = ui.models().into_iter().find(|m| m.path == req.path).ok_or_else(|| refuse("that model is not in the models folder"))?;
    // The old model's memory has to be free before the new one loads.
    let old = ui.server.lock().take();
    if let Some(mut old) = old {
        old.child.kill().await.ok();
    }
    let port = std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map_err(|e| anyhow!("no free port: {e}"))?.port();
    let (port_text, context) = (port.to_string(), req.context.map(|c| c.to_string()));
    let mut args: Vec<&std::ffi::OsStr> = vec!["serve".as_ref(), "--port".as_ref(), port_text.as_ref()];
    if let Some(c) = &context {
        args.extend::<[&std::ffi::OsStr; 2]>(["--context".as_ref(), c.as_ref()]);
    }
    if let Some(t) = req.tokenizer.as_deref().filter(|t| !t.trim().is_empty()) {
        args.extend::<[&std::ffi::OsStr; 2]>(["--tokenizer".as_ref(), t.trim().as_ref()]);
    }
    args.extend::<[&std::ffi::OsStr; 2]>(["--".as_ref(), model.path.as_os_str()]);
    let (child, log) = spawn(&args, if req.cpu { &[("LLM_FORCE_CPU", "1")] } else { &[] })?;
    *ui.server.lock() = Some(Running { model: model.name, port, child, log, ready: false });
    Ok(Json(json!({ "port": port })))
}

async fn stop(State(ui): State<Shared>) -> Answer {
    let old = ui.server.lock().take();
    if let Some(mut old) = old {
        old.child.kill().await.ok();
    }
    Ok(Json(json!({})))
}

/// `owner/name` as the hub allows it; also keeps options out of commands and
/// other paths out of URLs.
fn valid_repo(repo: &str) -> bool {
    let part = |p: &str| !p.is_empty() && !p.starts_with(['-', '.']) && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    repo.split_once('/').is_some_and(|(a, b)| part(a) && part(b))
}

async fn hub(ui: &Ui, path: &str, query: &[(&str, &str)]) -> Result<Value, Failure> {
    let r = ui.http.get(format!("{HUB}/api/{path}")).query(query).timeout(Duration::from_secs(20)).send().await.map_err(|e| anyhow!("Hugging Face does not answer: {e}"))?;
    if !r.status().is_success() {
        return Err(Failure(StatusCode::BAD_GATEWAY, format!("Hugging Face answered {}", r.status())));
    }
    Ok(r.json().await.map_err(|e| anyhow!("unreadable answer from Hugging Face: {e}"))?)
}

#[derive(Deserialize)]
struct Search {
    q: String,
}

async fn search(State(ui): State<Shared>, Query(s): Query<Search>) -> Answer {
    let found = hub(&ui, "models", &[("search", s.q.trim()), ("sort", "downloads"), ("limit", "20"), ("pipeline_tag", "text-generation")]).await?;
    let rows: Vec<Value> = found.as_array().into_iter().flatten().map(|m| json!({ "repo": m["id"], "downloads": m["downloads"] })).collect();
    Ok(Json(json!(rows)))
}

/// The files of a repository one can choose between.
async fn files(State(ui): State<Shared>, Query(s): Query<Search>) -> Answer {
    if !valid_repo(&s.q) {
        return Err(refuse("a repository looks like owner/name"));
    }
    let tree = hub(&ui, &format!("models/{}/tree/main", s.q), &[]).await?;
    let all: Vec<(&str, u64)> = tree.as_array().into_iter().flatten().filter_map(|f| Some((f["path"].as_str()?, f["size"].as_u64().unwrap_or(0)))).collect();
    let gguf: Vec<Value> =
        all.iter().filter(|(p, _)| p.ends_with(".gguf") && !p.contains("mmproj")).map(|(p, b)| json!({ "file": p, "bytes": b })).collect();
    let safetensors: u64 = all.iter().filter(|(p, _)| p.ends_with(".safetensors")).map(|(_, b)| b).sum();
    Ok(Json(json!({ "gguf": gguf, "safetensors": safetensors })))
}

#[derive(Deserialize)]
struct Pull {
    repo: String,
    file: Option<String>,
}

async fn pull(State(ui): State<Shared>, Json(p): Json<Pull>) -> Answer {
    if !valid_repo(&p.repo) || p.file.as_deref().is_some_and(|f| f.starts_with('-') || f.contains("..")) {
        return Err(refuse("a repository looks like owner/name"));
    }
    if ui.jobs.lock().iter().any(|j| j.repo == p.repo && j.done.is_none()) {
        return Err(refuse("that model is already downloading"));
    }
    let name = p.repo.split_once('/').map_or(p.repo.as_str(), |(_, n)| n);
    let to = ui.dirs.first().ok_or_else(|| anyhow!("no models folder"))?.join(name);
    let mut args: Vec<&std::ffi::OsStr> = vec!["pull".as_ref(), p.repo.as_ref(), "--output-dir".as_ref(), to.as_os_str()];
    if let Some(f) = &p.file {
        args.extend::<[&std::ffi::OsStr; 2]>(["--quant".as_ref(), f.as_ref()]);
    }
    let (child, log) = spawn(&args, &[])?;
    let mut jobs = ui.jobs.lock();
    let id = jobs.last().map_or(1, |j| j.id + 1);
    jobs.push(Job { id, repo: p.repo, child, log, done: None });
    Ok(Json(json!({ "id": id })))
}

async fn cancel(State(ui): State<Shared>, UrlPath(id): UrlPath<u64>) -> Answer {
    let job = {
        let mut jobs = ui.jobs.lock();
        let at = jobs.iter().position(|j| j.id == id).ok_or_else(|| Failure(StatusCode::NOT_FOUND, "no such download".into()))?;
        jobs.remove(at)
    };
    drop(job); // ends the process if it still runs
    Ok(Json(json!({})))
}

/// Passes a request on to the running model server.
async fn forward(State(ui): State<Shared>, req: Request) -> Response {
    let ("running", Some(port)) = ui.server_state() else {
        return Failure(StatusCode::SERVICE_UNAVAILABLE, "no model is running".into()).into_response();
    };
    let (parts, body) = req.into_parts();
    let path = parts.uri.path_and_query().map_or("/", |p| p.as_str());
    let Ok(body) = axum::body::to_bytes(body, 64 << 20).await else {
        return Failure(StatusCode::PAYLOAD_TOO_LARGE, "the request is too large".into()).into_response();
    };
    let mut out = ui.http.request(parts.method, format!("http://127.0.0.1:{port}{path}")).body(body);
    if let Some(t) = parts.headers.get(header::CONTENT_TYPE) {
        out = out.header(header::CONTENT_TYPE, t);
    }
    match out.send().await {
        Ok(r) => {
            let mut answer = Response::builder().status(r.status());
            if let Some(t) = r.headers().get(header::CONTENT_TYPE) {
                answer = answer.header(header::CONTENT_TYPE, t);
            }
            // Dropping the page's connection drops this one, which cancels
            // the generation.
            answer.body(Body::from_stream(r.bytes_stream())).unwrap_or_else(|e| Failure::from(anyhow!(e)).into_response())
        }
        Err(e) => Failure(StatusCode::BAD_GATEWAY, format!("the model server does not answer: {e}")).into_response(),
    }
}

async fn chats(State(ui): State<Shared>) -> Answer {
    Ok(Json(json!(ui.store.lock().chats()?)))
}

#[derive(Deserialize)]
struct NewChat {
    title: String,
    model: String,
}

async fn new_chat(State(ui): State<Shared>, Json(c): Json<NewChat>) -> Answer {
    Ok(Json(json!({ "id": ui.store.lock().create(&c.title, &c.model)? })))
}

async fn chat(State(ui): State<Shared>, UrlPath(id): UrlPath<i64>) -> Answer {
    Ok(Json(json!(ui.store.lock().messages(id)?)))
}

async fn add_message(State(ui): State<Shared>, UrlPath(id): UrlPath<i64>, Json(m): Json<Message>) -> Answer {
    if !matches!(m.role.as_str(), "user" | "assistant" | "system" | "tool") {
        return Err(refuse("unknown role"));
    }
    if !ui.store.lock().add(id, &m)? {
        return Err(Failure(StatusCode::NOT_FOUND, "no such chat".into()));
    }
    Ok(Json(json!({})))
}

async fn delete_chat(State(ui): State<Shared>, UrlPath(id): UrlPath<i64>) -> Answer {
    ui.store.lock().delete(id)?;
    Ok(Json(json!({})))
}

async fn tools(State(ui): State<Shared>) -> Answer {
    Ok(Json(ui.tools.view()?))
}

/// A mistake in what the user asked for, not a fault here.
fn told(r: Result<()>) -> Answer {
    r.map(|()| Json(json!({}))).map_err(|e| refuse(format!("{e:#}")))
}

#[derive(Deserialize)]
struct AddTool {
    id: String,
    folder: Option<String>,
}

async fn add_tool(State(ui): State<Shared>, Json(a): Json<AddTool>) -> Answer {
    told(ui.tools.add(&a.id, a.folder.as_deref()))
}

#[derive(Deserialize)]
struct SetTool {
    name: String,
    /// Absent: remove it.
    on: Option<bool>,
}

async fn set_tool(State(ui): State<Shared>, Json(s): Json<SetTool>) -> Answer {
    told(ui.tools.set(&s.name, s.on))
}

#[derive(Deserialize)]
struct ToolConfig {
    text: String,
}

async fn tool_config(State(ui): State<Shared>, Json(c): Json<ToolConfig>) -> Answer {
    told(ui.tools.replace(&c.text))
}

#[derive(Deserialize)]
struct CallTool {
    server: String,
    tool: String,
    arguments: Value,
}

async fn call_tool(State(ui): State<Shared>, Json(c): Json<CallTool>) -> Answer {
    // A failure is an answer too: the model reads it and can try again.
    let (text, failed) = ui.tools.call(&c.server, &c.tool, c.arguments).await.unwrap_or_else(|e| (format!("{e:#}"), true));
    Ok(Json(json!({ "text": text, "failed": failed })))
}

/// Lets through what this page itself sends. The host must be this machine by
/// name, which defeats sites that point their own name at it, and whatever
/// changes something needs a header other sites cannot send.
fn allowed(method: &Method, headers: &HeaderMap) -> bool {
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    let name = host.rsplit_once(':').filter(|(_, p)| p.chars().all(|c| c.is_ascii_digit())).map_or(host, |(n, _)| n);
    matches!(name, "127.0.0.1" | "localhost" | "[::1]") && (matches!(*method, Method::GET | Method::HEAD) || headers.contains_key("x-llm-ui"))
}

/// A new empty file that only this user can read, from its first moment.
fn private_file(path: &Path) -> Result<std::fs::File> {
    std::fs::remove_file(path).ok();
    let mut new = std::fs::OpenOptions::new();
    new.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut new, 0o600);
    new.open(path).with_context(|| format!("cannot create {}", path.display()))
}

const COOKIE: &str = "llm_ui";

/// The page's key: random, readable by this user only, and kept so that a
/// browser stays signed in when `llm ui` starts again.
fn page_key(file: &Path) -> Result<String> {
    let whole = |k: &str| k.len() == 32 && k.bytes().all(|b| b.is_ascii_hexdigit());
    if let Some(k) = std::fs::read_to_string(file).ok().filter(|k| whole(k)) {
        return Ok(k);
    }
    if let Some(dir) = file.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    let key = format!("{:032x}", rand::random::<u128>());
    std::io::Write::write_all(&mut private_file(file)?, key.as_bytes())?;
    Ok(key)
}

fn signed_in(headers: &HeaderMap, key: &str) -> bool {
    let sent = headers.get_all(header::COOKIE).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(';'));
    sent.filter_map(|c| c.trim().split_once('=')).any(|(name, value)| name == COOKIE && value == key)
}

async fn guard(State(key): State<Arc<str>>, req: Request, next: axum::middleware::Next) -> Response {
    if allowed(req.method(), req.headers()) {
        if req.uri().path() == "/" && req.uri().query().and_then(|q| q.strip_prefix("key=")) == Some(&*key) {
            // The key leaves the address bar and the history at once.
            let cookie = format!("{COOKIE}={key}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Lax");
            return (StatusCode::SEE_OTHER, [(header::LOCATION, "/".to_string()), (header::SET_COOKIE, cookie)]).into_response();
        }
        if !signed_in(req.headers(), &key) {
            const HELP: &str = "open the address that llm ui printed in its terminal; it contains the key to this page";
            return Failure(StatusCode::UNAUTHORIZED, HELP.into()).into_response();
        }
        let mut answer = next.run(req).await;
        // Other sites must not be able to put this page under a click.
        answer.headers_mut().insert(header::X_FRAME_OPTIONS, header::HeaderValue::from_static("SAMEORIGIN"));
        answer
    } else {
        Failure(StatusCode::FORBIDDEN, "this page only answers its own requests on this machine".into()).into_response()
    }
}

/// The page and its API, over models in `dirs` and chats in the file
/// `chats_file`, next to `mcp.json` with the tools. Answers only browsers that
/// opened `/?key=` with `key`.
pub fn router(dirs: Vec<PathBuf>, chats_file: &Path, key: &str) -> Result<Router> {
    let ui = Arc::new(Ui {
        dirs,
        tools: Tools::new(chats_file.with_file_name("mcp.json"))?,
        http: reqwest::Client::new(),
        server: Mutex::new(None),
        jobs: Mutex::new(Vec::new()),
        store: Mutex::new(Store::open(chats_file)?),
    });
    if let Err(e) = ui.tools.sync() {
        println!("Tools are off: {e:#}");
    }
    Ok(Router::new()
        .route("/", get(|| async { Html(include_str!("page.html")) }))
        .route("/api/state", get(state))
        .route("/api/search", get(search))
        .route("/api/files", get(files))
        .route("/api/pull", post(pull))
        .route("/api/pull/{id}/cancel", post(cancel))
        .route("/api/load", post(load))
        .route("/api/stop", post(stop))
        .route("/api/chats", get(chats).post(new_chat))
        .route("/api/chats/{id}", get(chat).post(add_message).delete(delete_chat))
        .route("/api/tools", get(tools))
        .route("/api/tools/add", post(add_tool))
        .route("/api/tools/set", post(set_tool))
        .route("/api/tools/config", post(tool_config))
        .route("/api/tools/call", post(call_tool))
        .route("/v1/{*path}", get(forward).post(forward))
        .route("/metrics", get(forward))
        .route("/dashboard", get(forward))
        .route("/dashboard/frame", get(forward))
        .layer(axum::middleware::from_fn_with_state(Arc::<str>::from(key), guard))
        .layer(axum::extract::DefaultBodyLimit::max(64 << 20))
        .with_state(ui))
}

#[derive(clap::Args, Debug)]
pub struct UiArgs {
    /// Folder with models; downloads go to the first one. Repeatable.
    /// Default: `models` here if it exists, else the user's data folder.
    #[arg(long = "models-dir")]
    pub models_dirs: Vec<PathBuf>,

    /// TCP port on this machine.
    #[arg(short, long, default_value_t = 8090)]
    pub port: u16,

    /// SQLite file chats are kept in, next to `mcp.json` with the tools
    /// (default: the user's data folder).
    #[arg(long)]
    pub chats: Option<PathBuf>,

    /// Open the page in the default browser.
    #[arg(long)]
    pub open: bool,
}

fn open_in_browser(url: &str) {
    let (program, first): (&str, &[&str]) = if cfg!(windows) {
        ("rundll32", &["url.dll,FileProtocolHandler"])
    } else if cfg!(target_os = "macos") {
        ("open", &[])
    } else {
        ("xdg-open", &[])
    };
    if let Err(e) = Command::new(program).args(first).arg(url).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
        println!("No browser could be opened ({e}); open the address yourself.");
    }
}

fn data_dir() -> Result<PathBuf> {
    let set = |v: &str| std::env::var_os(v).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = set("XDG_DATA_HOME").or_else(|| set("LOCALAPPDATA")).or_else(|| set("HOME").map(|h| h.join(".local/share")));
    match base {
        Some(b) => Ok(b.join("llm-rs")),
        None => bail!("no data folder found; pass --chats and --models-dir"),
    }
}

pub async fn execute(args: UiArgs) -> Result<()> {
    let chats = args.chats.map_or_else(|| data_dir().map(|d| d.join("chats.sqlite")), Ok)?;
    let dirs = match args.models_dirs {
        given if !given.is_empty() => given,
        _ if Path::new("models").is_dir() => vec!["models".into()],
        _ => vec![data_dir()?.join("models")],
    };
    let key = page_key(&chats.with_file_name("ui-key"))?;
    let app = router(dirs, &chats, &key)?;
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", args.port)).await.with_context(|| format!("port {} is not free", args.port))?;
    let address = format!("http://127.0.0.1:{}/?key={key}", args.port);
    println!("llm-rs is open at {address}\nChats are kept in {}", chats.display());
    if args.open {
        open_in_browser(&address);
    }
    // Ends without waiting for open streams; dropping the state ends the
    // child processes.
    tokio::select! {
        r = axum::serve(listener, app) => Ok(r?),
        _ = asked_to_end() => Ok(()),
    }
}

async fn asked_to_end() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
        return;
    }
    tokio::signal::ctrl_c().await.ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_page_itself_is_let_in() {
        let h = |host: &str, own: bool| {
            let mut h = HeaderMap::new();
            h.insert(header::HOST, host.parse().unwrap());
            if own {
                h.insert("x-llm-ui", "1".parse().unwrap());
            }
            h
        };
        assert!(allowed(&Method::GET, &h("127.0.0.1:8090", false)) && allowed(&Method::POST, &h("localhost:8090", true)));
        assert!(!allowed(&Method::POST, &h("127.0.0.1:8090", false)));
        for host in ["evil.example", "127.0.0.1.evil.example:8090", ""] {
            assert!(!allowed(&Method::GET, &h(host, true)), "{host}");
        }
    }

    #[test]
    fn the_key_is_kept_and_private() -> Result<()> {
        let d = std::env::temp_dir().join(format!("llm_ui_key_{}", std::process::id()));
        let file = d.join("ui-key");
        let key = page_key(&file)?;
        assert_eq!((key.len(), page_key(&file)?), (32, key.clone()));
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&file)?.permissions()) & 0o777, 0o600);
        std::fs::write(&file, "")?;
        assert_ne!(page_key(&file)?, "");
        let with = |c: &str| HeaderMap::from_iter([(header::COOKIE, c.parse().unwrap())]);
        assert!(signed_in(&with(&format!("a=b; llm_ui={key}")), &key));
        for bad in ["llm_ui=", "llm_ui=x", "x=1", &format!("x{COOKIE}={key}")] {
            assert!(!signed_in(&with(bad), &key), "{bad}");
        }
        assert!(!signed_in(&HeaderMap::new(), &key));
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn repositories_are_owner_and_name() {
        assert!(valid_repo("Qwen/Qwen2.5-0.5B-Instruct-GGUF"));
        for bad in ["", "qwen", "--list/x", "a/--force", "a/b/c", "../x", "a/..", "a/b?x=1", "a b/c"] {
            assert!(!valid_repo(bad), "{bad}");
        }
    }

    #[test]
    fn models_are_files_and_folders() -> Result<()> {
        let d = std::env::temp_dir().join(format!("llm_ui_models_{}", std::process::id()));
        std::fs::create_dir_all(d.join("hf"))?;
        for f in ["a.gguf", "mmproj-a.gguf", "hf/config.json", "hf/model.safetensors", "hf/graph.ir.constants.safetensors"] {
            std::fs::write(d.join(f), "12345")?;
        }
        let mut found = Vec::new();
        models_in(&d, 1, &mut found);
        found.sort_by_key(|m| m.name.clone());
        let got: Vec<_> = found.iter().map(|m| (m.name.as_str(), m.format, m.bytes)).collect();
        assert_eq!(got, [("a.gguf", "GGUF", 5), ("hf", "safetensors", 5)]);
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }
}
