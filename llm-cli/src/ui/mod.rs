//! `llm ui`: a local web page to download models, load one, serve it, chat
//! with it and watch it.
//!
//! This process holds no model. Downloads (`llm pull`) and the server
//! (`llm serve`) run as child processes, so a failed load or a crash leaves
//! the page working and its message readable. Requests for the running model
//! (`/v1/*`, `/metrics`) are passed on to it. Chats are kept in
//! an SQLite file on this machine.
//!
//! It starts programs, so it listens on this machine only, refuses requests
//! other web sites could make a browser send, and answers only pages that hold
//! the key of the address it prints (see `guard`). Without the key, other users
//! of a shared machine could read chats. So the key must not show in a process
//! list or reach another port: a browser gets it from a private file and keeps
//! it in the page's own storage, as cookies go to every port of a machine.

pub mod manage;
mod mcp;
mod store;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, ensure, Context, Result};
use axum::body::Body;
use axum::extract::{Path as UrlPath, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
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
    /// For the model server.
    local: reqwest::Client,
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

/// For requests to `url`. A proxy set for the internet cannot reach a server
/// on this machine, and is not to see what is sent to it.
pub(crate) fn client_for(url: &str) -> reqwest::ClientBuilder {
    let host = reqwest::Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_string));
    let here = host.is_some_and(|h| h == "localhost" || h.trim_matches(['[', ']']).parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()));
    let client = reqwest::Client::builder();
    if here { client.no_proxy() } else { client }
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

/// Set for the programs the page starts: their input ends when the page does,
/// even if it was killed and could not end them.
const FROM_PAGE: &str = "LLM_FROM_PAGE";

/// Calls `then` once the page that started this program is gone. Never for a
/// program started in another way, whose input may be closed from the start.
pub fn when_page_ends(then: impl FnOnce() + Send + 'static) {
    if std::env::var_os(FROM_PAGE).is_some() {
        std::thread::spawn(move || {
            std::io::copy(&mut std::io::stdin(), &mut std::io::sink()).ok();
            then();
        });
    }
}

/// This program's file, to start it again.
fn program() -> Result<PathBuf> {
    let file = std::env::current_exe()?;
    ensure!(file.exists(), "llm was updated or moved while this page was running: end `llm ui` and start it again");
    Ok(file)
}

fn spawn(args: &[&std::ffi::OsStr], env: &[(&str, &str)]) -> Result<(Child, Log)> {
    let mut child = Command::new(program()?)
        .args(args)
        // The page would not know that key, and the model would refuse it.
        .env_remove("LLM_API_KEY")
        .envs(env.iter().copied())
        .env("NO_COLOR", "1")
        .env(FROM_PAGE, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // A download ends with its input, after removing its unfinished file.
        .kill_on_drop(!args.iter().any(|a| *a == "pull"))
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
        let up = ui.local.get(format!("http://127.0.0.1:{port}/health")).timeout(Duration::from_millis(500)).send().await;
        if up.is_ok_and(|r| r.status().is_success()) {
            if let Some(r) = ui.server.lock().as_mut().filter(|r| r.port == port) {
                r.ready = true;
            }
        }
    }
    let (status, port) = ui.server_state();
    let server = ui.server.lock().as_ref().map(|r| ((r.model.clone(), r.path.clone()), r.log.lock().iter().rev().take(40).rev().cloned().collect::<Vec<_>>()));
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
    let (which, log) = server.unzip();
    let (model, path) = which.unzip();
    let shared = ui.server.lock().as_ref().is_some_and(|r| r.shared);
    Ok(Json(json!({ "server": { "state": status, "port": port, "model": model, "path": path, "log": log, "shared": shared }, "jobs": jobs, "models": models })))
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
    /// Look for a small model that writes ahead: `--draft auto`.
    #[serde(default)]
    draft: bool,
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
    // Such as a device, which has no end.
    if let Some(t) = tokenizer.as_deref().map(Path::new) {
        let known = t.extension().is_some_and(|e| e.eq_ignore_ascii_case("json") || e.eq_ignore_ascii_case("gguf"));
        if !known || !t.is_file() {
            return Err(refuse(format!("{} is not a tokenizer.json or a GGUF file", t.display())));
        }
    }
    if req.shared && key.is_none() {
        return Err(refuse("set a key before you let other computers in"));
    }
    program()?; // or the running model would be ended for nothing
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
    if req.draft {
        args.push("--draft=auto".into());
    }
    if req.cpu {
        args.push("--cpu".into());
    }
    // A chat is sent whole each time, with its images and clips.
    args.push(format!("--max-body-bytes={MAX_BODY}").into());
    // The user sees the answer grow and can stop it, so neither a clock nor
    // the usual limit does; a slow computer takes long for a long answer.
    args.extend(["--request-timeout-secs=86400".into(), "--max-tokens-limit=1048576".into()]);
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

/// This version and the newest one. Asked for by a click only: the page tells
/// no one that it is open.
async fn newest() -> Answer {
    let latest = crate::update::latest().await?;
    Ok(Json(json!({ "current": crate::update::CURRENT, "newer": crate::update::newer(&latest, crate::update::CURRENT), "latest": latest })))
}

async fn update(State(ui): State<Shared>) -> Answer {
    let mut jobs = ui.jobs.lock();
    if jobs.iter_mut().any(|j| j.kind == "update" && matches!(j.child.try_wait(), Ok(None))) {
        return Err(refuse("the update is running already"));
    }
    let (child, log) = spawn(&["update".as_ref()], &[])?;
    jobs.push_job("llm-rs".into(), "update", child, log);
    Ok(Json(json!({})))
}

/// What `llm devices` finds.
async fn device() -> Answer {
    let out = Command::new(program()?).arg("devices").env("NO_COLOR", "1").output().await.map_err(|e| anyhow!(e))?;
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
    if !models::valid_repo(&s.q) {
        return Err(refuse("a repository looks like owner/name"));
    }
    let tree = hub(&ui.http, &format!("models/{}/tree/main", s.q), &[]).await?;
    let all: Vec<(&str, u64)> = tree.as_array().into_iter().flatten().filter_map(|f| Some((f["path"].as_str()?, f["size"].as_u64().unwrap_or(0)))).collect();
    let gguf = versions(&all);
    let safetensors: u64 = all.iter().filter(|(p, _)| p.ends_with(".safetensors")).map(|(_, b)| b).sum();
    Ok(Json(json!({ "gguf": gguf, "safetensors": safetensors })))
}

/// The GGUF models among `all`; a split one is one entry with all its files.
fn versions(all: &[(&str, u64)]) -> Vec<Value> {
    let mut out: Vec<(String, u64, usize)> = Vec::new();
    for &(path, bytes) in all.iter().filter(|(p, _)| p.ends_with(".gguf") && !p.contains("mmproj")) {
        let (name, part) = models::whole_of(path);
        match out.iter_mut().find(|o| part.is_some() && o.2 > 1 && o.0 == name) {
            Some(o) => o.1 += bytes,
            None => out.push((name, bytes, part.map_or(1, |p| p.1))),
        }
    }
    out.into_iter().map(|(file, bytes, files)| json!({ "file": file, "bytes": bytes, "files": files })).collect()
}

#[derive(Deserialize)]
struct Pull {
    repo: String,
    file: Option<String>,
}

async fn pull(State(ui): State<Shared>, Json(p): Json<Pull>) -> Answer {
    if !models::valid_repo(&p.repo) || p.file.as_deref().is_some_and(|f| f.starts_with('-') || f.contains("..")) {
        return Err(refuse("a repository looks like owner/name"));
    }
    if ui.jobs.lock().iter().any(|j| j.repo == p.repo && j.done.is_none()) {
        return Err(refuse("that model is already downloading"));
    }
    let to = ui.dirs.first().ok_or_else(|| anyhow!("no models folder"))?;
    let mut args: Vec<&std::ffi::OsStr> = vec!["pull".as_ref(), p.repo.as_ref(), "--models-dir".as_ref(), to.as_os_str()];
    if let Some(f) = &p.file {
        args.extend::<[&std::ffi::OsStr; 2]>(["--quant".as_ref(), f.as_ref()]);
    }
    let (child, log) = spawn(&args, &[])?;
    Ok(Json(json!({ "id": ui.jobs.lock().push_job(p.repo, "pull", child, log) })))
}

async fn cancel(State(ui): State<Shared>, UrlPath(id): UrlPath<u64>) -> Answer {
    let mut job = {
        let mut jobs = ui.jobs.lock();
        let at = jobs.iter().position(|j| j.id == id).ok_or_else(|| Failure(StatusCode::NOT_FOUND, "no such download".into()))?;
        jobs.remove(at)
    };
    // Waiting closes its input, at which it cleans up and ends.
    if tokio::time::timeout(Duration::from_secs(5), job.child.wait()).await.is_err() {
        job.child.kill().await.ok();
    }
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
    let mut out = ui.local.request(parts.method, format!("http://127.0.0.1:{port}{path}")).body(body);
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
    let store = ui.store.lock();
    let rev = store.rev(id)?.ok_or_else(|| Failure(StatusCode::NOT_FOUND, "no such chat".into()))?;
    Ok(Json(json!({ "rev": rev, "messages": store.messages(id)? })))
}

/// The revision of the chat that the page shows.
#[derive(Deserialize)]
struct Seen {
    rev: i64,
}

/// The new revision, or why nothing was written.
fn written(done: bool, seen: Seen) -> Answer {
    if !done {
        return Err(Failure(StatusCode::CONFLICT, "this chat was changed or deleted in another tab: open it again from the list".into()));
    }
    Ok(Json(json!({ "rev": seen.rev + 1 })))
}

async fn add_message(State(ui): State<Shared>, UrlPath(id): UrlPath<i64>, Query(seen): Query<Seen>, Json(m): Json<Message>) -> Answer {
    if !known_role(&m.role) {
        return Err(refuse("unknown role"));
    }
    let done = ui.store.lock().add(id, seen.rev, &m)?;
    written(done, seen)
}

/// Replaces a chat's messages: after an edit, a deletion or another try.
async fn set_messages(State(ui): State<Shared>, UrlPath(id): UrlPath<i64>, Query(seen): Query<Seen>, Json(all): Json<Vec<Message>>) -> Answer {
    if all.iter().any(|m| !known_role(&m.role)) {
        return Err(refuse("unknown role"));
    }
    let done = ui.store.lock().replace(id, seen.rev, &all)?;
    written(done, seen)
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

/// The file with the tools, for editing. It may hold keys, so it is sent only
/// when the page shows it.
async fn tool_file(State(ui): State<Shared>) -> Answer {
    Ok(Json(json!({ "text": ui.tools.text()? })))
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

/// Whether the request names this machine as its host, which defeats sites that
/// point their own name at it.
fn allowed(headers: &HeaderMap) -> bool {
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    let name = host.rsplit_once(':').filter(|(_, p)| p.chars().all(|c| c.is_ascii_digit())).map_or(host, |(n, _)| n);
    matches!(name, "127.0.0.1" | "localhost" | "[::1]")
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

/// The header with the key. Other sites cannot send it.
const KEY: &str = "x-llm-ui";
/// Held the key before that, and is removed from browsers that still have it.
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

fn old_cookie(headers: &HeaderMap, key: &str) -> bool {
    let sent = headers.get_all(header::COOKIE).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(';'));
    sent.filter_map(|c| c.trim().split_once('=')).any(|(name, value)| name == COOKIE && crate::server::same(value.as_bytes(), key.as_bytes()))
}

async fn guard(State(key): State<Arc<str>>, req: Request, next: axum::middleware::Next) -> Response {
    if allowed(req.headers()) {
        // The page itself is no secret, and takes the key from its address.
        let page = req.uri().path() == "/";
        if page && old_cookie(req.headers(), &key) {
            let gone = format!("{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax");
            return (StatusCode::SEE_OTHER, [(header::LOCATION, format!("/#key={key}")), (header::SET_COOKIE, gone)]).into_response();
        }
        if !page && req.headers().get(KEY).is_none_or(|k| !crate::server::same(k.as_bytes(), key.as_bytes())) {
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
/// `chats_file`, next to `mcp.json` with the tools. Answers only requests with
/// `key`, which the page takes from its address, `/#key=`: browsers send that part to no
/// server, so it is in no log.
pub fn router(dirs: Vec<PathBuf>, chats_file: &Path, key: &str) -> Result<Router> {
    let ui = Arc::new(Ui {
        dirs,
        tools: Tools::new(chats_file.with_file_name("mcp.json")),
        http: reqwest::Client::new(),
        local: client_for("http://127.0.0.1").build()?,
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
        .route("/api/update", get(newest).post(update))
        .route("/api/adapters", get(adapters))
        .route("/api/chats", get(chats).post(new_chat))
        .route("/api/chats/{id}", get(chat).post(add_message).put(set_messages).delete(delete_chat))
        .route("/api/tools", get(tools))
        .route("/api/tools/add", post(add_tool))
        .route("/api/tools/set", post(set_tool))
        .route("/api/tools/config", get(tool_file).post(tool_config))
        .route("/api/tools/call", post(call_tool))
        .route("/v1/{*path}", get(forward).post(forward))
        .route("/metrics", get(forward))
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

/// A page only this user can read that leads to the address with the key. It
/// goes when dropped.
struct SignIn(PathBuf);

impl SignIn {
    /// In `home` and not hidden, as browsers from a Snap see nothing else.
    fn new(home: &Path, address: &str) -> Result<Self> {
        let file = home.join("llm-rs-sign-in.html");
        let text = format!("<!doctype html><meta charset=\"utf-8\"><title>llm-rs</title><script>location.replace(\"{address}\")</script><a href=\"{address}\">Open llm-rs</a>");
        std::io::Write::write_all(&mut private_file(&file)?, text.as_bytes())?;
        Ok(Self(file))
    }
}

impl Drop for SignIn {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

/// Opens the page and gives the browser `time` to start. Everybody can see the
/// arguments of programs, so not with the key in them. On Windows only the user
/// can.
async fn open_page(address: String, time: Duration) {
    if cfg!(windows) {
        return open_in_browser(address.as_ref());
    }
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).context("there is no home folder");
    match home.and_then(|h| SignIn::new(Path::new(&h), &address)) {
        Ok(page) => {
            open_in_browser(page.0.as_ref());
            tokio::time::sleep(time).await;
        }
        Err(e) => println!("No browser could be opened ({e:#}); open the address yourself."),
    }
}

fn open_in_browser(url: &std::ffi::OsStr) {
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
    let address = format!("http://127.0.0.1:{}/#key={key}", args.port);
    // Locked by the page on this port as long as it runs: whatever else has
    // the port must not be sent the key.
    let lock = std::fs::File::create(chats.with_file_name(format!("ui-{}.lock", args.port)))?;
    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", args.port)).await {
        Err(_) if matches!(lock.try_lock(), Err(std::fs::TryLockError::WouldBlock)) => {
            println!("llm-rs is already open at {address}");
            if args.open {
                open_page(address, Duration::from_secs(15)).await;
            }
            return Ok(());
        }
        l => l.with_context(|| format!("port {} is not free", args.port))?,
    };
    lock.try_lock().ok();
    // After the port, as it starts the tools.
    let app = router(dirs, &chats, &key)?;
    println!("llm-rs is open at {address}\nChats are kept in {}", chats.display());
    if args.open {
        tokio::spawn(open_page(address, Duration::from_secs(60)));
    }
    // Ends without waiting for open streams; dropping the state ends the
    // child processes.
    tokio::select! {
        r = axum::serve(listener, app) => Ok(r?),
        _ = asked_to_end() => Ok(()),
    }
}

/// Ends on Ctrl-C, on SIGTERM and with the page that started this program.
pub async fn asked_to_end() {
    let (tx, rx) = tokio::sync::oneshot::channel();
    when_page_ends(|| {
        tx.send(()).ok();
    });
    let page = async {
        if rx.await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    tokio::select! {
        _ = signalled() => {}
        _ = page => {}
    }
}

async fn signalled() {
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
        let h = |host: &str| HeaderMap::from_iter([(header::HOST, host.parse().unwrap())]);
        assert!(allowed(&h("127.0.0.1:8090")) && allowed(&h("localhost:8090")));
        for host in ["evil.example", "127.0.0.1.evil.example:8090", ""] {
            assert!(!allowed(&h(host)), "{host}");
        }
    }

    #[tokio::test]
    async fn only_the_header_opens_the_page_api() -> Result<()> {
        use tower::ServiceExt;
        let d = std::env::temp_dir().join(format!("llm_ui_guard_{}", std::process::id()));
        let app = router(vec![d.join("models")], &d.join("chats.sqlite"), "k3y")?;
        let ask = |method: &str, path: &str, header: &str, value: &str| {
            let r = Request::builder().method(method).uri(path).header(header::HOST, "127.0.0.1:1").header(header, value);
            let body = if method == "GET" { "" } else { "{\"title\":\"t\",\"model\":\"m\"}" };
            app.clone().oneshot(r.header(header::CONTENT_TYPE, "application/json").body(Body::from(body)).unwrap())
        };
        assert_eq!(ask("GET", "/", "x", "").await?.status(), 200);
        assert_eq!(ask("GET", "/api/chats", KEY, "k3y").await?.status(), 200);
        for (header, value) in [("x", ""), (KEY, "1"), (KEY, ""), ("cookie", "llm_ui=k3y")] {
            assert_eq!(ask("GET", "/api/chats", header, value).await?.status(), 401, "{header} {value}");
            assert_eq!(ask("POST", "/api/chats", header, value).await?.status(), 401, "{header} {value}");
        }
        // A browser that signed in before keeps working, without the cookie.
        let old = ask("GET", "/", "cookie", "llm_ui=k3y").await?;
        assert_eq!((old.status().as_u16(), &old.headers()[header::LOCATION]), (303, &header::HeaderValue::from_static("/#key=k3y")));
        assert!(old.headers()[header::SET_COOKIE].to_str()?.contains("Max-Age=0"));
        assert_eq!(ask("GET", "/", "cookie", "llm_ui=other").await?.status(), 200);
        // Two tabs: the second one writes from an old state.
        assert_eq!(ask("POST", "/api/chats", KEY, "k3y").await?.status(), 200);
        let put = |rev: i64| {
            let r = Request::builder().method("PUT").uri(format!("/api/chats/1?rev={rev}")).header(header::HOST, "localhost").header(KEY, "k3y");
            app.clone().oneshot(r.header(header::CONTENT_TYPE, "application/json").body(Body::from("[{\"role\":\"user\",\"content\":\"x\"}]")).unwrap())
        };
        assert_eq!((put(0).await?.status().as_u16(), put(0).await?.status().as_u16(), put(1).await?.status().as_u16()), (200, 409, 200));
        // Windows deletes no open file, and the page's own tasks may still
        // hold the database.
        drop(app);
        let _ = std::fs::remove_dir_all(&d);
        Ok(())
    }

    #[test]
    fn the_browser_gets_the_key_from_a_private_file() -> Result<()> {
        let d = std::env::temp_dir().join(format!("llm_ui_sign_in_{}", std::process::id()));
        std::fs::create_dir_all(&d)?;
        let page = SignIn::new(&d, "http://127.0.0.1:1/#key=k3y")?;
        let file = page.0.clone();
        assert!(std::fs::read_to_string(&file)?.contains("location.replace(\"http://127.0.0.1:1/#key=k3y\")"));
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&file)?.permissions()) & 0o777, 0o600);
        drop(page);
        assert!(!file.exists());
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn a_split_model_is_one_entry() {
        let got = versions(&[("a-Q4.gguf", 1), ("a-q8-00001-of-00002.gguf", 5), ("mmproj-a.gguf", 9), ("a-q8-00002-of-00002.gguf", 3), ("README.md", 2)]);
        assert_eq!(got, [json!({ "file": "a-Q4.gguf", "bytes": 1, "files": 1 }), json!({ "file": "a-q8.gguf", "bytes": 8, "files": 2 })]);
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
        assert!(old_cookie(&with(&format!("a=b; llm_ui={key}")), &key));
        for bad in ["llm_ui=", "llm_ui=x", "x=1", &format!("x{COOKIE}={key}")] {
            assert!(!old_cookie(&with(bad), &key), "{bad}");
        }
        assert!(!old_cookie(&HeaderMap::new(), &key));
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn repositories_are_owner_and_name() {
        assert!(models::valid_repo("Qwen/Qwen2.5-0.5B-Instruct-GGUF"));
        for bad in ["", "qwen", "--list/x", "a/--force", "a/b/c", "../x", "a/..", "a/b?x=1", "a b/c"] {
            assert!(!models::valid_repo(bad), "{bad}");
        }
    }
}
