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

pub mod manage;
mod mcp;
mod store;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use axum::body::Body;
use axum::extract::{Path as UrlPath, Query, Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};

use mcp::Tools;
use crate::models::{self, data_dir, Model};
use store::{Message, Store};

const HUB: &str = "https://huggingface.co";
const LOG_LINES: usize = 200;

type Log = Arc<Mutex<VecDeque<String>>>;

struct Running {
    model: String,
    path: PathBuf,
    /// What the server asks of every request, if anything.
    key: Option<String>,
    /// Whether other computers can reach it.
    shared: bool,
    port: u16,
    child: Child,
    log: Log,
    ready: bool,
}

struct Job {
    id: u64,
    repo: String,
    /// `pull` or `bench`.
    kind: &'static str,
    child: Child,
    log: Log,
    /// `None` while it runs, then whether it succeeded.
    done: Option<bool>,
}

trait Jobs {
    fn push_job(&mut self, name: String, kind: &'static str, child: Child, log: Log) -> u64;
}

impl Jobs for Vec<Job> {
    fn push_job(&mut self, repo: String, kind: &'static str, child: Child, log: Log) -> u64 {
        let id = self.last().map_or(1, |j| j.id + 1);
        self.push(Job { id, repo, kind, child, log, done: None });
        id
    }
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

impl Ui {
    fn models(&self) -> Vec<Model> {
        models::list(&self.dirs)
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
            json!({ "id": j.id, "repo": j.repo, "kind": j.kind, "state": state, "log": j.log.lock().iter().rev().take(8).rev().collect::<Vec<_>>() })
        })
        .collect();
    let u = ui.clone();
    let models = tokio::task::spawn_blocking(move || u.models()).await.map_err(|e| anyhow!(e))?;
    let (model, log) = server.unzip();
    let shared = ui.server.lock().as_ref().is_some_and(|r| r.shared);
    Ok(Json(json!({ "server": { "state": status, "port": port, "model": model, "log": log, "shared": shared }, "jobs": jobs, "models": models })))
}

#[derive(Deserialize)]
struct Load {
    path: PathBuf,
    #[serde(default)]
    cpu: bool,
    context: Option<u32>,
    tokenizer: Option<String>,
    /// How exactly the context is kept: `--kv-cache`.
    kv: Option<String>,
    /// Always the same port, for other programs. Else any that is free.
    port: Option<u16>,
    #[serde(default)]
    shared: bool,
    key: Option<String>,
}

impl Ui {
    fn model(&self, path: &Path) -> Result<Model, Failure> {
        self.models().into_iter().find(|m| m.path == path).ok_or_else(|| refuse("that model is not in the models folder"))
    }

    /// Ends the running server and waits until its memory is free.
    async fn end_server(&self) {
        let old = self.server.lock().take();
        if let Some(mut old) = old {
            old.child.kill().await.ok();
        }
    }
}

async fn load(State(ui): State<Shared>, Json(req): Json<Load>) -> Answer {
    let model = ui.model(&req.path)?;
    let given = |v: &Option<String>| v.as_deref().map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
    let (key, tokenizer) = (given(&req.key), given(&req.tokenizer));
    if req.shared && key.is_none() {
        return Err(refuse("set a key before you let other computers in"));
    }
    ui.end_server().await;
    let host = if req.shared { "0.0.0.0" } else { "127.0.0.1" };
    let port = std::net::TcpListener::bind((host, req.port.unwrap_or(0)))
        .and_then(|l| l.local_addr())
        .map_err(|e| refuse(format!("port {} is not free: {e}", req.port.unwrap_or(0))))?
        .port();
    let mut args: Vec<std::ffi::OsString> = ["serve", "--host", host, "--port"].map(Into::into).to_vec();
    args.push(port.to_string().into());
    if let Some(c) = req.context {
        args.extend(["--context".into(), c.to_string().into()]);
    }
    if let Some(t) = tokenizer {
        args.push(format!("--tokenizer={t}").into());
    }
    if let Some(kv) = given(&req.kv) {
        args.push(format!("--kv-cache={kv}").into());
    }
    if req.cpu {
        args.push("--cpu".into());
    }
    // A chat is sent whole each time, with its images and clips.
    args.push(format!("--max-body-bytes={MAX_BODY}").into());
    // With an adapter folder the server is strict about model names, which
    // other programs often leave at some default. So only if it is of use.
    // The server follows no link out of these, so a linked adapter is named.
    for (_, path) in models::adapters(&ui.dirs) {
        let linked = path.is_symlink().then(|| path.canonicalize().ok()).flatten();
        for dir in path.parent().into_iter().chain(linked.as_deref()) {
            if !args.iter().any(|a| a == dir.as_os_str()) {
                args.extend(["--lora-dir".into(), dir.into()]);
            }
        }
    }
    args.extend(["--".into(), model.path.clone().into()]);
    let args: Vec<&std::ffi::OsStr> = args.iter().map(|a| a.as_os_str()).collect();
    // Not as an argument, which other users of the machine could see.
    let (child, log) = spawn(&args, key.as_deref().map(|k| ("LLM_API_KEY", k)).as_slice())?;
    *ui.server.lock() = Some(Running { model: model.name, path: model.path, key, shared: req.shared, port, child, log, ready: false });
    Ok(Json(json!({ "port": port })))
}

#[derive(Deserialize)]
struct Chosen {
    path: PathBuf,
}

async fn remove(State(ui): State<Shared>, Json(c): Json<Chosen>) -> Answer {
    let model = ui.model(&c.path)?;
    if ui.server.lock().as_ref().is_some_and(|r| r.path == model.path) {
        ui.end_server().await;
    }
    Ok(Json(json!({ "freed": models::remove(&ui.dirs, &model)? })))
}

/// Measures a model's speed in a process of its own.
async fn bench(State(ui): State<Shared>, Json(c): Json<Chosen>) -> Answer {
    let model = ui.model(&c.path)?;
    if !matches!(ui.server_state().0, "stopped" | "failed") {
        return Err(refuse("stop the loaded model first, so that the test has the memory to itself"));
    }
    let args = ["bench".as_ref(), "--concurrency=1,4,8".as_ref(), "--max-new-tokens=64".as_ref(), "--".as_ref(), model.path.as_os_str()];
    let (child, log) = spawn(&args, &[])?;
    ui.jobs.lock().push_job(model.name, "bench", child, log);
    Ok(Json(json!({})))
}

/// What `llm devices` finds.
async fn device() -> Answer {
    let out = Command::new(std::env::current_exe().map_err(|e| anyhow!(e))?).arg("devices").env("NO_COLOR", "1").output().await.map_err(|e| anyhow!(e))?;
    Ok(Json(json!({ "text": String::from_utf8_lossy(&out.stdout) })))
}

async fn adapters(State(ui): State<Shared>) -> Answer {
    let found: Vec<Value> = models::adapters(&ui.dirs).into_iter().map(|(name, path)| json!({ "name": name, "path": path.canonicalize().unwrap_or(path) })).collect();
    Ok(Json(json!(found)))
}

async fn stop(State(ui): State<Shared>) -> Answer {
    ui.end_server().await;
    Ok(Json(json!({})))
}

/// `owner/name` as the hub allows it; also keeps options out of commands and
/// other paths out of URLs.
fn valid_repo(repo: &str) -> bool {
    let part = |p: &str| !p.is_empty() && !p.starts_with(['-', '.']) && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    repo.split_once('/').is_some_and(|(a, b)| part(a) && part(b))
}

async fn hub(http: &reqwest::Client, path: &str, query: &[(&str, &str)]) -> Result<Value, Failure> {
    let r = http.get(format!("{HUB}/api/{path}")).query(query).timeout(Duration::from_secs(20)).send().await.map_err(|e| anyhow!("Hugging Face does not answer: {e}"))?;
    if !r.status().is_success() {
        return Err(Failure(StatusCode::BAD_GATEWAY, format!("Hugging Face answered {}", r.status())));
    }
    Ok(r.json().await.map_err(|e| anyhow!("unreadable answer from Hugging Face: {e}"))?)
}

#[derive(Deserialize)]
struct Search {
    q: String,
}

/// Text models on the hub that match `text`, the most downloaded first.
pub async fn search_hub(http: &reqwest::Client, text: &str) -> Result<Vec<Value>> {
    let found = hub(http, "models", &[("search", text.trim()), ("sort", "downloads"), ("limit", "20"), ("pipeline_tag", "text-generation")]).await.map_err(|f| anyhow!(f.1))?;
    Ok(found.as_array().into_iter().flatten().map(|m| json!({ "repo": m["id"], "downloads": m["downloads"] })).collect())
}

async fn search(State(ui): State<Shared>, Query(s): Query<Search>) -> Answer {
    Ok(Json(json!(search_hub(&ui.http, &s.q).await.map_err(|e| Failure(StatusCode::BAD_GATEWAY, format!("{e:#}")))?)))
}

/// The files of a repository one can choose between.
async fn files(State(ui): State<Shared>, Query(s): Query<Search>) -> Answer {
    if !valid_repo(&s.q) {
        return Err(refuse("a repository looks like owner/name"));
    }
    let tree = hub(&ui.http, &format!("models/{}/tree/main", s.q), &[]).await?;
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
    Ok(Json(json!({ "id": ui.jobs.lock().push_job(p.repo, "pull", child, log) })))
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
/// Largest request the page can make.
const MAX_BODY: usize = 64 << 20;

async fn forward(State(ui): State<Shared>, req: Request) -> Response {
    let ("running", Some(port)) = ui.server_state() else {
        return Failure(StatusCode::SERVICE_UNAVAILABLE, "no model is running".into()).into_response();
    };
    let (parts, body) = req.into_parts();
    let path = parts.uri.path_and_query().map_or("/", |p| p.as_str());
    let Ok(body) = axum::body::to_bytes(body, MAX_BODY).await else {
        return Failure(StatusCode::PAYLOAD_TOO_LARGE, "the request is too large".into()).into_response();
    };
    let mut out = ui.http.request(parts.method, format!("http://127.0.0.1:{port}{path}")).body(body);
    if let Some(key) = ui.server.lock().as_ref().and_then(|r| r.key.as_ref()) {
        out = out.bearer_auth(key);
    }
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
    if !known_role(&m.role) {
        return Err(refuse("unknown role"));
    }
    if !ui.store.lock().add(id, &m)? {
        return Err(Failure(StatusCode::NOT_FOUND, "no such chat".into()));
    }
    Ok(Json(json!({})))
}

/// Replaces a chat's messages: after an edit, a deletion or another try.
async fn set_messages(State(ui): State<Shared>, UrlPath(id): UrlPath<i64>, Json(all): Json<Vec<Message>>) -> Answer {
    if all.iter().any(|m| !known_role(&m.role)) {
        return Err(refuse("unknown role"));
    }
    if !ui.store.lock().replace(id, &all)? {
        return Err(Failure(StatusCode::NOT_FOUND, "no such chat".into()));
    }
    Ok(Json(json!({})))
}

fn known_role(role: &str) -> bool {
    matches!(role, "user" | "assistant" | "system" | "tool")
}

async fn delete_chat(State(ui): State<Shared>, UrlPath(id): UrlPath<i64>) -> Answer {
    ui.store.lock().delete(id)?;
    Ok(Json(json!({})))
}

async fn tools(State(ui): State<Shared>) -> Answer {
    // The file may have been changed by `llm tools` or by hand.
    ui.tools.sync().ok();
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
        .route("/api/remove", post(remove))
        .route("/api/bench", post(bench))
        .route("/api/device", get(device))
        .route("/api/adapters", get(adapters))
        .route("/api/chats", get(chats).post(new_chat))
        .route("/api/chats/{id}", get(chat).post(add_message).put(set_messages).delete(delete_chat))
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
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY))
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

pub async fn execute(args: UiArgs) -> Result<()> {
    let chats = args.chats.map_or_else(|| data_dir().map(|d| d.join("chats.sqlite")), Ok)?;
    let dirs = models::folders(args.models_dirs)?;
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
}
