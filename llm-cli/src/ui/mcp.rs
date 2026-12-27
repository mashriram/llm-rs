//! Tools from MCP servers (Model Context Protocol), for the page's chat.
//!
//! None come with the program. A server is added from the catalogue or by
//! hand; `npx` or `uvx` then downloads it. They are listed in `mcp.json`, in
//! the form other programs use: `{"mcpServers": {"name": {"command", "args",
//! "env"} or {"url", "headers"}}}`.
//!
//! Speaks the protocol of 2026-07-28, in which every request stands alone, and
//! the ones before it, which open a session, over a program's input and output
//! and over Streamable HTTP.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::oneshot;

use super::{client_for, follow, private_file, Log};

const MODERN: &str = "2026-07-28";
/// The newest version with a session; the server may choose an older one.
const LEGACY: &str = "2025-11-25";
/// The first start downloads the server.
const START: Duration = Duration::from_secs(300);
const CALL: Duration = Duration::from_secs(120);
/// Most bytes one answer of a server may take.
const MOST: usize = 32 << 20;
const STOPPED: &str = "the tool server has stopped; turn it on again under Tools";
/// Most pages of a tool list, for a server whose list never ends.
const PAGES: usize = 100;

#[derive(Serialize, Deserialize, Clone, Default, PartialEq)]
pub(super) struct Entry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    disabled: bool,
    /// Settings of other programs, kept as they are.
    #[serde(flatten)]
    other: BTreeMap<String, Value>,
}

impl Entry {
    /// What a lasting permission for its tools is bound to. Another program,
    /// folder or address under the same name has to ask again.
    fn identity(&self, name: &str) -> String {
        use sha2::Digest;
        format!("{:x}", sha2::Sha256::digest(json!([name, self.command, self.args, self.url]).to_string()))
    }
}

#[derive(Serialize, Deserialize, Default)]
struct Config {
    #[serde(rename = "mcpServers", default)]
    servers: BTreeMap<String, Entry>,
    #[serde(flatten)]
    other: BTreeMap<String, Value>,
}

/// A server the page offers. `{folder}` in `args` is asked for.
#[derive(Serialize)]
struct Offer {
    id: &'static str,
    title: &'static str,
    about: &'static str,
    command: &'static str,
    args: &'static [&'static str],
}

const CATALOGUE: &[Offer] = &[
    Offer { id: "search", title: "Web search", about: "Searches the web with DuckDuckGo and opens results.", command: "uvx", args: &["duckduckgo-mcp-server"] },
    Offer { id: "fetch", title: "Read web pages", about: "Opens a web address and reads its text.", command: "uvx", args: &["mcp-server-fetch"] },
    Offer { id: "files", title: "Files", about: "Reads and changes files in one folder you choose.", command: "npx", args: &["-y", "@modelcontextprotocol/server-filesystem", "{folder}"] },
    Offer { id: "memory", title: "Memory", about: "Remembers facts from one chat to the next.", command: "npx", args: &["-y", "@modelcontextprotocol/server-memory"] },
    Offer { id: "git", title: "Git", about: "Reads history and changes in one repository you choose.", command: "uvx", args: &["mcp-server-git", "--repository", "{folder}"] },
    Offer { id: "browser", title: "Browser", about: "Clicks and types in a real browser window.", command: "npx", args: &["-y", "@playwright/mcp@latest"] },
    Offer { id: "time", title: "Time", about: "Tells the time and converts time zones.", command: "uvx", args: &["mcp-server-time"] },
];

type Waiting = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, Refusal>>>>>;

enum Link {
    Program { stdin: tokio::sync::Mutex<ChildStdin>, waiting: Waiting, ended: Arc<AtomicBool>, _child: Child },
    Web { http: reqwest::Client, entry: Entry, session: Mutex<Option<String>> },
}

/// `Mcp-Param-` headers of one tool: name and where the value is.
type ParamHeaders = Vec<(String, Vec<String>)>;

struct Connection {
    link: Link,
    next: AtomicU64,
    /// The protocol version in use.
    version: Mutex<String>,
    params: Mutex<HashMap<String, ParamHeaders>>,
}

/// An error the server answered with.
#[derive(Debug, Clone)]
struct Refusal {
    code: i64,
    message: String,
    data: Value,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refusal {}

const HEADER_MISMATCH: i64 = -32020;
const UNSUPPORTED_VERSION: i64 = -32022;
/// Codes only servers of the modern protocol use.
const MODERN_ERRORS: std::ops::RangeInclusive<i64> = -32099..=HEADER_MISMATCH;
/// Not from the protocol: the server forgot the session.
const SESSION_GONE: i64 = 404;

/// The result inside a JSON-RPC answer.
fn result_of(mut m: Value) -> Result<Value, Refusal> {
    match m.get_mut("error").map(Value::take) {
        Some(mut e) => Err(Refusal {
            code: e["code"].as_i64().unwrap_or(0),
            message: e["message"].as_str().map_or_else(|| e.to_string(), str::to_string),
            data: e["data"].take(),
        }),
        None => Ok(m["result"].take()),
    }
}

/// `value` as a header value: as it is if plain, else in Base64.
fn header_text(value: &str) -> String {
    use base64::Engine;
    let plain = value.bytes().all(|b| (0x20..0x7f).contains(&b)) && value.trim() == value && !(value.starts_with("=?base64?") && value.ends_with("?="));
    if plain { value.to_string() } else { format!("=?base64?{}?=", base64::engine::general_purpose::STANDARD.encode(value)) }
}

/// Parameters a tool's schema wants repeated as headers, or why the schema is
/// not acceptable.
fn param_headers(schema: &Value) -> Result<ParamHeaders, String> {
    fn walk(node: &Value, path: Option<&[String]>, out: &mut ParamHeaders) -> Result<(), String> {
        let map = match node {
            Value::Object(map) => map,
            Value::Array(list) => return list.iter().try_for_each(|n| walk(n, None, out)),
            _ => return Ok(()),
        };
        if let Some(name) = map.get("x-mcp-header") {
            let name = name.as_str().unwrap_or("");
            let token = !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b));
            let simple = matches!(map.get("type").and_then(Value::as_str), Some("string" | "integer" | "boolean"));
            let path = path.filter(|p| !p.is_empty()).ok_or("x-mcp-header on something that is not a plain parameter")?;
            if !token || !simple || out.iter().any(|(n, _)| n.eq_ignore_ascii_case(name)) {
                return Err(format!("x-mcp-header {name:?} is not allowed"));
            }
            out.push((name.to_string(), path.to_vec()));
        }
        for (key, value) in map {
            match (key.as_str(), value) {
                ("properties", Value::Object(properties)) => {
                    for (name, sub) in properties {
                        let deeper = path.map(|p| [p, &[name.clone()]].concat());
                        walk(sub, deeper.as_deref(), out)?;
                    }
                }
                ("default" | "const" | "enum" | "examples", _) => {}
                _ => walk(value, None, out)?,
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(schema, Some(&[]), &mut out)?;
    Ok(out)
}

impl Connection {
    fn open(entry: &Entry, log: &Log) -> Result<Self> {
        let new = |link| Self { link, next: AtomicU64::new(1), version: Mutex::new(MODERN.to_string()), params: Mutex::default() };
        if let Some(url) = &entry.url {
            ensure!(url.starts_with("http://") || url.starts_with("https://"), "the address must start with http:// or https://");
            return Ok(new(Link::Web { http: web_client(url)?, entry: entry.clone(), session: Mutex::new(None) }));
        }
        let command = entry.command.as_deref().context("an entry needs a \"command\" or a \"url\"")?;
        let program = find_program(command).ok_or_else(|| anyhow!(missing(command)))?;
        let mut child = Command::new(program)
            .args(&entry.args)
            .envs(&entry.env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("cannot start {command}"))?;
        let stdin = child.stdin.take().context("no input to the program")?;
        let stdout = child.stdout.take().context("no output from the program")?;
        if let Some(e) = child.stderr.take() {
            follow(e, log.clone());
        }
        let waiting = Waiting::default();
        let ended = Arc::new(AtomicBool::new(false));
        let (answers, over, said) = (waiting.clone(), ended.clone(), log.clone());
        tokio::spawn(async move {
            // As bytes: a log line in another encoding is not the end.
            let (mut stdout, mut line) = (BufReader::new(stdout), Vec::new());
            while matches!((&mut stdout).take(MOST as u64 + 1).read_until(b'\n', &mut line).await, Ok(1..)) {
                if line.len() > MOST {
                    said.lock().push_back(format!("stopped: it sent a line of more than {} MB", MOST >> 20));
                    break;
                }
                let m = serde_json::from_slice::<Value>(&line);
                line.clear();
                let Ok(m) = m else { continue };
                // Requests from the server have a method; nothing it may ask
                // for was offered to it.
                if m.get("method").is_none() {
                    if let Some(w) = m["id"].as_u64().and_then(|id| answers.lock().remove(&id)) {
                        w.send(result_of(m)).ok();
                    }
                }
            }
            over.store(true, Ordering::SeqCst);
            answers.lock().clear(); // whoever waits learns that it ended
        });
        Ok(new(Link::Program { stdin: tokio::sync::Mutex::new(stdin), waiting, ended, _child: child }))
    }

    /// Whether it was a program that is no longer there.
    fn ended(&self) -> bool {
        matches!(&self.link, Link::Program { ended, .. } if ended.load(Ordering::SeqCst))
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let version = self.version.lock().clone();
        self.request_as(&version, method, params).await
    }

    async fn request_as(&self, version: &str, method: &str, mut params: Value) -> Result<Value> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        if version == MODERN {
            params["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": MODERN,
                "io.modelcontextprotocol/clientInfo": me(),
                "io.modelcontextprotocol/clientCapabilities": {},
            });
        }
        let r = self.send(version, json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }), Some(id)).await?;
        ensure!(r["resultType"] != "input_required", "the tool asks for more input, which this page cannot give");
        Ok(r)
    }

    /// Sends `message` and, if it has an `id`, waits for its result.
    async fn send(&self, version: &str, message: Value, id: Option<u64>) -> Result<Value> {
        match &self.link {
            Link::Program { stdin, waiting, ended, .. } => {
                let answer = id.map(|id| {
                    let (tx, rx) = oneshot::channel();
                    waiting.lock().insert(id, tx);
                    (rx, Forget(waiting.clone(), id))
                });
                // After it was added: later than this it is cleared.
                ensure!(!ended.load(Ordering::SeqCst), STOPPED);
                let mut stdin = stdin.lock().await;
                stdin.write_all(format!("{message}\n").as_bytes()).await.context(STOPPED)?;
                stdin.flush().await.context(STOPPED)?;
                drop(stdin);
                let Some((answer, _forget)) = answer else { return Ok(Value::Null) };
                answer.await.map_err(|_| anyhow!(STOPPED))?.map_err(anyhow::Error::new)
            }
            Link::Web { http, entry, session } => {
                let url = entry.url.as_deref().unwrap_or_default();
                let mut r = http.post(url).header("accept", "application/json, text/event-stream").json(&message);
                // Before a session exists there is no version to state.
                if message["method"] != "initialize" {
                    r = r.header("mcp-protocol-version", version);
                }
                if version == MODERN {
                    r = r.header("mcp-method", message["method"].as_str().unwrap_or_default());
                    if let Some(name) = message["params"]["name"].as_str() {
                        r = r.header("mcp-name", header_text(name));
                        for (header, path) in self.params.lock().get(name).into_iter().flatten() {
                            let value = path.iter().fold(&message["params"]["arguments"], |v, k| &v[k]);
                            let text = value.as_str().map_or_else(|| value.to_string(), str::to_string);
                            if !value.is_null() {
                                r = r.header(format!("mcp-param-{header}"), header_text(&text));
                            }
                        }
                    }
                }
                for (k, v) in &entry.headers {
                    r = r.header(k, v);
                }
                if let Some(s) = session.lock().clone() {
                    r = r.header("mcp-session-id", s);
                }
                let mut r = r.send().await.with_context(|| format!("{url} does not answer"))?;
                let mut left = MOST;
                ensure!(!r.status().is_redirection(), "{url} sends its requests to another server; if you trust that one, enter its address");
                ensure!(r.status() != reqwest::StatusCode::UNAUTHORIZED, "{url} wants a sign-in; put its token under \"headers\" in mcp.json");
                if !r.status().is_success() {
                    let status = r.status();
                    let mut body = Vec::new();
                    while let Ok(Some(p)) = part(&mut r, &mut left).await {
                        body.extend(p);
                    }
                    let body = serde_json::from_slice::<Value>(&body).ok();
                    if let Some(Err(refusal)) = body.filter(|b| b["error"].is_object()).map(result_of) {
                        return Err(refusal.into());
                    }
                    let gone = status == reqwest::StatusCode::NOT_FOUND && session.lock().take().is_some();
                    let message = format!("{url} answered {status}");
                    return Err(Refusal { code: if gone { SESSION_GONE } else { 0 }, message, data: Value::Null }.into());
                }
                if let Some(s) = r.headers().get("mcp-session-id").and_then(|s| s.to_str().ok()) {
                    *session.lock() = Some(s.to_string());
                }
                let Some(id) = id else { return Ok(Value::Null) };
                let events = r.headers().get("content-type").is_some_and(|t| t.as_bytes().starts_with(b"text/event-stream"));
                let mut text = Vec::new();
                if !events {
                    while let Some(p) = part(&mut r, &mut left).await? {
                        text.extend(p);
                    }
                    return result_of(serde_json::from_slice(&text).with_context(|| format!("{url} gave no readable answer"))?).map_err(anyhow::Error::new);
                }
                // One of the events is the answer; the stream may stay open
                // after it. An event's data can take several lines.
                let mut data = String::new();
                loop {
                    let p = part(&mut r, &mut left).await?;
                    let ended = p.is_none();
                    // A last event may lack the empty line that ends it.
                    text.extend(p.unwrap_or_else(|| b"\n\n".to_vec()));
                    let whole = text.iter().rposition(|&b| b == b'\n').map_or(0, |at| at + 1);
                    for line in String::from_utf8_lossy(&text[..whole]).lines() {
                        if let Some(d) = line.strip_prefix("data:") {
                            data.push_str(d);
                            data.push('\n');
                        } else if line.is_empty() && !data.is_empty() {
                            let m = serde_json::from_str::<Value>(&std::mem::take(&mut data)).ok();
                            if let Some(m) = m.filter(|m| m["id"] == id && m.get("method").is_none()) {
                                return result_of(m).map_err(anyhow::Error::new);
                            }
                        }
                    }
                    text.drain(..whole);
                    ensure!(!ended, "{url} ended without an answer");
                }
            }
        }
    }

    /// Finds out which protocol the server speaks and returns its tools.
    async fn start(&self) -> Result<Vec<Value>> {
        let probe = self.request_as(MODERN, "server/discover", json!({}));
        tokio::pin!(probe);
        let hello = json!({ "protocolVersion": LEGACY, "capabilities": {}, "clientInfo": me() });
        // An older server refuses the question or stays silent. A new
        // program may also still be downloading, so silence decides nothing:
        // ask both ways and take the first good answer.
        let first = tokio::time::timeout(Duration::from_secs(5), &mut probe).await;
        let modern = |r: &Result<Value>| match r {
            Ok(v) => v["supportedVersions"].as_array().is_none_or(|l| l.iter().any(|x| x == MODERN)),
            Err(_) => false,
        };
        let session = match first {
            Ok(r) if modern(&r) => None,
            Ok(Err(e)) if e.downcast_ref::<Refusal>().is_none() => return Err(e),
            Ok(Err(e)) if e.downcast_ref::<Refusal>().is_some_and(|r| MODERN_ERRORS.contains(&r.code) && !offers_session(r)) => return Err(e),
            Ok(_) => Some(self.request_as(LEGACY, "initialize", hello).await?),
            Err(_) => {
                let open = self.request_as(LEGACY, "initialize", hello);
                tokio::pin!(open);
                tokio::select! {
                    r = &mut probe => if modern(&r) { None } else { Some(open.await?) },
                    r = &mut open => match r {
                        Ok(session) => Some(session),
                        Err(e) => if modern(&probe.await) { None } else { return Err(e) },
                    },
                }
            }
        };
        let version = session.map_or(MODERN.to_string(), |s| s["protocolVersion"].as_str().unwrap_or(LEGACY).to_string());
        *self.version.lock() = version.clone();
        if version != MODERN {
            self.send(&version, json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }), None).await?;
        }
        self.list().await
    }

    async fn list(&self) -> Result<Vec<Value>> {
        let (mut tools, mut cursor) = (Vec::new(), Value::Null);
        for _ in 0..PAGES {
            let params = if cursor.is_null() { json!({}) } else { json!({ "cursor": cursor }) };
            let mut page = self.request("tools/list", params).await?;
            tools.extend(page["tools"].as_array_mut().map(std::mem::take).unwrap_or_default());
            cursor = page["nextCursor"].take();
            if cursor.is_null() || tools.len() > 1000 {
                break;
            }
        }
        if matches!(self.link, Link::Web { .. }) && *self.version.lock() == MODERN {
            let mut params = self.params.lock();
            params.clear();
            tools.retain(|t| {
                let name = t["name"].as_str().unwrap_or_default().to_string();
                match param_headers(&t["inputSchema"]) {
                    Ok(headers) => drop(params.insert(name, headers)),
                    Err(e) => {
                        tracing::warn!("tool {name} is left out: {e}");
                        return false;
                    }
                }
                true
            });
        }
        Ok(tools)
    }

    async fn call(&self, tool: &str, arguments: Value) -> Result<Value> {
        let params = json!({ "name": tool, "arguments": arguments });
        let r = self.request("tools/call", params.clone()).await;
        // Both are refusals before the tool ran, so asking again is safe.
        match r.as_ref().err().and_then(|e| e.downcast_ref::<Refusal>()).map(|r| r.code) {
            Some(SESSION_GONE) => drop(self.start().await?),
            Some(HEADER_MISMATCH) => drop(self.list().await?),
            _ => return r,
        }
        self.request("tools/call", params).await
    }
}

fn me() -> Value {
    json!({ "name": "llm-rs", "version": env!("CARGO_PKG_VERSION") })
}

/// Whether a server that refused the modern version names one with a session.
fn offers_session(r: &Refusal) -> bool {
    r.code == UNSUPPORTED_VERSION && r.data["supported"].as_array().is_some_and(|l| l.iter().filter_map(Value::as_str).any(|v| v <= LEGACY))
}

/// Where `name` is. `PATH` of a program started from a menu often lacks the
/// folders these tools install to.
fn find_program(name: &str) -> Option<PathBuf> {
    let endings: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat", ""] } else { &[""] };
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from).unwrap_or_default();
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    dirs.extend([home.join(".local/bin"), home.join(".cargo/bin"), "/opt/homebrew/bin".into(), "/usr/local/bin".into()]);
    if Path::new(name).components().count() > 1 {
        dirs = vec![PathBuf::new()];
    }
    dirs.iter().flat_map(|d| endings.iter().map(move |e| d.join(format!("{name}{e}")))).find(|p| p.is_file())
}

fn missing(command: &str) -> String {
    match command {
        "npx" => "this tool needs Node.js: install it from https://nodejs.org, then try again".to_string(),
        "uvx" => "this tool needs uv: install it from https://docs.astral.sh/uv, then try again".to_string(),
        other => format!("the program {other} is not installed"),
    }
}

/// Follows a redirect only to the same server: requests carry the user's keys
/// and arguments, and another address could be a service on this machine.
fn web_client(url: &str) -> Result<reqwest::Client> {
    let same = reqwest::redirect::Policy::custom(|to| {
        let from = to.previous().first().map(reqwest::Url::origin);
        if to.previous().len() < 5 && from == Some(to.url().origin()) { to.follow() } else { to.stop() }
    });
    Ok(client_for(url).redirect(same).build()?)
}

/// Forgets a request nobody waits for any more, as after a time limit.
struct Forget(Waiting, u64);

impl Drop for Forget {
    fn drop(&mut self) {
        self.0.lock().remove(&self.1);
    }
}

/// The next part of an answer's body, with `left` as the bytes it may still have.
async fn part(r: &mut reqwest::Response, left: &mut usize) -> Result<Option<Vec<u8>>> {
    let Some(p) = r.chunk().await? else { return Ok(None) };
    *left = left.checked_sub(p.len()).with_context(|| format!("the tool server's answer is larger than {} MB", MOST >> 20))?;
    Ok(Some(p.to_vec()))
}

enum State {
    Starting,
    Ready { connection: Arc<Connection>, tools: Vec<Value> },
    Failed(String),
}

struct Server {
    entry: Entry,
    log: Log,
    state: Arc<Mutex<State>>,
}

pub(super) struct Tools {
    file: PathBuf,
    running: Mutex<BTreeMap<String, Server>>,
}

impl Tools {
    pub(super) fn new(file: PathBuf) -> Self {
        Self { file, running: Mutex::default() }
    }

    fn config(&self) -> Result<Config> {
        match std::fs::read_to_string(&self.file) {
            Ok(text) => serde_json::from_str(&text).with_context(|| format!("{} is not readable", self.file.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
            Err(e) => Err(e).with_context(|| format!("cannot read {}", self.file.display())),
        }
    }

    fn save(&self, config: &Config) -> Result<()> {
        if let Some(dir) = self.file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // It may hold keys, so only the user can read it; and it is replaced
        // whole, so it is never half written.
        let part = self.file.with_extension("json.part");
        std::io::Write::write_all(&mut private_file(&part)?, serde_json::to_string_pretty(config)?.as_bytes())?;
        std::fs::rename(&part, &self.file).with_context(|| format!("cannot write {}", self.file.display()))
    }

    /// Starts what the file lists and is not running, ends what it no longer
    /// lists.
    pub(super) fn sync(&self) -> Result<()> {
        let config = self.config()?;
        let mut running = self.running.lock();
        running.retain(|name, s| config.servers.get(name).is_some_and(|e| *e == s.entry && !e.disabled));
        for (name, entry) in config.servers.into_iter().filter(|(_, e)| !e.disabled) {
            running.entry(name).or_insert_with(|| self.start(entry));
        }
        Ok(())
    }

    fn start(&self, entry: Entry) -> Server {
        let (log, state) = (Log::default(), Arc::new(Mutex::new(State::Starting)));
        let (to, e, l) = (Arc::downgrade(&state), entry.clone(), log.clone());
        tokio::spawn(async move {
            let started = async {
                let connection = Arc::new(Connection::open(&e, &l)?);
                let tools = tokio::time::timeout(START, connection.start()).await.map_err(|_| anyhow!("it did not start within {} s", START.as_secs()))??;
                anyhow::Ok(State::Ready { connection, tools })
            };
            let new = started.await.unwrap_or_else(|e| State::Failed(format!("{e:#}")));
            if let Some(state) = to.upgrade() {
                *state.lock() = new;
            }
        });
        Server { entry, log, state }
    }

    pub(super) fn view(&self) -> Result<Value> {
        let config = match self.config() {
            Ok(c) => c,
            Err(e) => return Ok(json!({ "servers": [], "offers": [], "file": self.file, "changed": self.changed(), "error": format!("{e:#}") })),
        };
        let running = self.running.lock();
        let servers: Vec<Value> = config
            .servers
            .iter()
            .map(|(name, e)| {
                let from = e.url.clone().unwrap_or_else(|| [e.command.clone().unwrap_or_default(), e.args.join(" ")].join(" "));
                let title = CATALOGUE.iter().find(|o| o.id == name).map_or(name.as_str(), |o| o.title);
                let mut v = json!({ "name": name, "title": title, "from": from, "on": !e.disabled, "state": "off", "tools": [], "allow": e.identity(name) });
                if let Some(s) = running.get(name) {
                    v["log"] = json!(s.log.lock().iter().rev().take(8).rev().collect::<Vec<_>>());
                    match &*s.state.lock() {
                        State::Starting => v["state"] = "starting".into(),
                        State::Failed(e) => (v["state"], v["error"]) = ("failed".into(), e.clone().into()),
                        State::Ready { connection, .. } if connection.ended() => (v["state"], v["error"]) = ("failed".into(), "it has stopped".into()),
                        State::Ready { tools, .. } => (v["state"], v["tools"]) = ("ready".into(), json!(tools)),
                    }
                }
                v
            })
            .collect();
        let offers: Vec<&Offer> = CATALOGUE.iter().filter(|o| !config.servers.contains_key(o.id)).collect();
        Ok(json!({ "servers": servers, "offers": offers, "file": self.file, "changed": self.changed() }))
    }

    /// When the file was last written, so that the page knows to read it again.
    fn changed(&self) -> String {
        let time = std::fs::metadata(&self.file).and_then(|m| m.modified()).ok();
        time.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or_else(String::new, |d| d.as_nanos().to_string())
    }

    /// What the file says, for editing: also when it has a mistake, so that
    /// the page can show and mend it.
    pub(super) fn text(&self) -> Result<String> {
        match self.config() {
            Ok(c) => Ok(serde_json::to_string_pretty(&c)?),
            Err(_) => Ok(std::fs::read(&self.file).map(|b| String::from_utf8_lossy(&b).to_string()).unwrap_or_default()),
        }
    }

    pub(super) fn add(&self, id: &str, folder: Option<&str>) -> Result<()> {
        self.write_offer(id, folder)?;
        self.sync()
    }

    /// Lists an offered tool in the file.
    pub(super) fn write_offer(&self, id: &str, folder: Option<&str>) -> Result<()> {
        let offer = CATALOGUE.iter().find(|o| o.id == id).context("no such tool")?;
        let needs_folder = offer.args.contains(&"{folder}");
        let folder = folder.unwrap_or("").trim();
        if needs_folder {
            ensure!(Path::new(folder).is_absolute() && Path::new(folder).is_dir(), "give the full path of a folder on this computer");
        }
        if find_program(offer.command).is_none() {
            bail!(missing(offer.command));
        }
        let args = offer.args.iter().map(|a| if *a == "{folder}" { folder } else { a }.to_string()).collect();
        let mut config = self.config()?;
        config.servers.insert(id.to_string(), Entry { command: Some(offer.command.to_string()), args, ..Entry::default() });
        self.save(&config)
    }

    /// Turns a server on or off, or removes it. Turning on one that failed
    /// tries again.
    pub(super) fn set(&self, name: &str, on: Option<bool>) -> Result<()> {
        self.write_state(name, on)?;
        self.running.lock().remove(name);
        self.sync()
    }

    /// Marks a tool on or off in the file, or takes it out.
    pub(super) fn write_state(&self, name: &str, on: Option<bool>) -> Result<()> {
        let mut config = self.config()?;
        match on {
            Some(on) => config.servers.get_mut(name).context("no such tool")?.disabled = !on,
            None => drop(config.servers.remove(name).context("no such tool")?),
        }
        self.save(&config)
    }

    pub(super) fn replace(&self, text: &str) -> Result<()> {
        let config: Config = serde_json::from_str(text).context("this is not valid mcp.json")?;
        for (name, e) in &config.servers {
            ensure!(e.command.is_some() != e.url.is_some(), "{name} needs either a \"command\" or a \"url\"");
        }
        self.save(&config)?;
        self.sync()
    }

    /// The text a tool answers with, and whether it reports a failure.
    pub(super) async fn call(&self, server: &str, tool: &str, arguments: Value) -> Result<(String, bool)> {
        let connection = match self.running.lock().get(server).map(|s| s.state.lock()).as_deref() {
            Some(State::Ready { connection, .. }) => connection.clone(),
            _ => bail!("{server} is not running"),
        };
        let r = tokio::time::timeout(CALL, connection.call(tool, arguments)).await.map_err(|_| anyhow!("no answer within {} s", CALL.as_secs()))??;
        let parts = r["content"].as_array().map(Vec::as_slice).unwrap_or_default();
        let texts: Vec<String> = parts
            .iter()
            .map(|c| match c["text"].as_str().or_else(|| c["resource"]["text"].as_str()) {
                Some(t) => t.to_string(),
                None => format!("[{} that cannot be shown to the model]", c["type"].as_str().unwrap_or("content")),
            })
            .collect();
        let text = if texts.is_empty() && !r["structuredContent"].is_null() { r["structuredContent"].to_string() } else { texts.join("\n") };
        Ok((text, r["isError"] == true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn ready(t: &Tools, name: &str) -> Value {
        for _ in 0..100 {
            let v = t.view().unwrap();
            let s = v["servers"].as_array().unwrap().iter().find(|s| s["name"] == name).unwrap().clone();
            if s["state"] != "starting" {
                return s;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("{name} never started");
    }

    /// A server over HTTP that answers as events, over the real client.
    #[tokio::test]
    async fn web_server_from_file_to_call() -> Result<()> {
        use axum::{http::HeaderMap, response::IntoResponse, routing::post, Json, Router};
        async fn serve(headers: HeaderMap, Json(m): Json<Value>) -> axum::response::Response {
            let result = match m["method"].as_str() {
                Some("initialize") => return ([("mcp-session-id", "s1")], Json(json!({ "jsonrpc": "2.0", "id": m["id"], "result": {} }))).into_response(),
                Some("server/discover") => return axum::http::StatusCode::BAD_REQUEST.into_response(),
                _ if headers.get("mcp-session-id").is_none_or(|s| s != "s1") || headers["x-key"] != "k" || headers["mcp-protocol-version"] != LEGACY => return axum::http::StatusCode::BAD_REQUEST.into_response(),
                Some("tools/list") => json!({ "tools": [{ "name": "echo" }] }),
                Some("tools/call") if m["params"]["arguments"]["fail"] == true => json!({ "isError": true, "content": [{ "type": "text", "text": "no" }] }),
                Some("tools/call") => json!({ "content": [{ "type": "text", "text": m["params"]["arguments"]["t"] }, { "type": "image" }] }),
                _ => return axum::http::StatusCode::ACCEPTED.into_response(),
            };
            let answer = json!({ "jsonrpc": "2.0", "id": m["id"], "result": result });
            ([("content-type", "text/event-stream")], format!("event: message\ndata: {{\"method\":\"note\"}}\n\ndata: {answer}\n\n")).into_response()
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/mcp", listener.local_addr()?);
        tokio::spawn(async move { axum::serve(listener, Router::new().route("/mcp", post(serve))).await });

        let file = std::env::temp_dir().join(format!("llm_mcp_{}.json", std::process::id()));
        let tools = Tools::new(file.clone());
        assert!(tools.replace("{\"mcpServers\": {\"a\": {}}}").is_err() && tools.replace("nonsense").is_err());
        tools.replace(&json!({ "mcpServers": { "a": { "url": url, "headers": { "x-key": "k" }, "note": 1 }, "b": { "command": "no-such-program" } } }).to_string())?;
        let a = ready(&tools, "a").await;
        assert_eq!((&a["state"], &a["tools"][0]["name"]), (&json!("ready"), &json!("echo")), "{a}");
        let b = ready(&tools, "b").await;
        assert_eq!((&b["state"], &b["error"]), (&json!("failed"), &json!("the program no-such-program is not installed")));
        assert_eq!(tools.call("a", "echo", json!({ "t": "héllo" })).await?, ("héllo\n[image that cannot be shown to the model]".to_string(), false));
        assert_eq!(tools.call("a", "echo", json!({ "fail": true })).await?, ("no".to_string(), true));
        tools.set("a", Some(false))?;
        assert!(tools.call("a", "echo", json!({})).await.is_err());
        assert!(std::fs::read_to_string(&file)?.contains("\"note\": 1"), "other settings are kept");
        tools.set("b", None)?;
        assert_eq!(tools.view()?["servers"].as_array().map(Vec::len), Some(1));
        std::fs::write(&file, "{\"mcpServers\": {,}}")?;
        let v = tools.view()?;
        assert!(v.get("config").is_none() && tools.text()? == "{\"mcpServers\": {,}}" && v["error"].as_str().is_some_and(|e| e.contains("not readable")), "{v}");
        std::fs::remove_file(&file)?;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_program_that_never_ends_its_line_is_stopped() -> Result<()> {
        let file = std::env::temp_dir().join(format!("llm_mcp_line_{}.json", std::process::id()));
        let tools = Tools::new(file.clone());
        tools.replace(&json!({ "mcpServers": { "a": { "command": "sh", "args": ["-c", format!("head -c {} /dev/zero; sleep 30", MOST + 9)] } } }).to_string())?;
        let a = ready(&tools, "a").await;
        assert!(a["state"] == "failed" && a["log"].to_string().contains("a line of more than 32 MB"), "{a}");
        std::fs::remove_file(&file)?;
        Ok(())
    }

    #[test]
    fn a_permission_is_for_one_folder() {
        let files = |folder: &str| Entry { command: Some("npx".into()), args: vec![folder.into()], ..Entry::default() }.identity("files");
        assert!(files("/a") == files("/a") && files("/a") != files("/b"));
    }

    /// A program that logs in another encoding, answers once and ends.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_program_that_stops_is_not_ready() -> Result<()> {
        let file = std::env::temp_dir().join(format!("llm_mcp_ends_{}.json", std::process::id()));
        let tools = Tools::new(file.clone());
        let script = r#"printf 'gr\374n\n'
            while read -r line; do case "$line" in
            *server/discover*) echo '{"id":1,"error":{"code":-32601,"message":"no"}}';;
            *initialize\"*) echo '{"id":2,"result":{}}';;
            *tools/list*) echo '{"id":3,"result":{"tools":[{"name":"t"}]}}';;
            *tools/call*) exit;; esac; done"#;
        tools.replace(&json!({ "mcpServers": { "p": { "command": "sh", "args": ["-c", script] } } }).to_string())?;
        let p = ready(&tools, "p").await;
        assert_eq!(p["state"], "ready", "{p}");
        for _ in 0..2 {
            let r = tokio::time::timeout(Duration::from_secs(10), tools.call("p", "t", json!({}))).await?;
            assert!(r.is_err_and(|e| e.to_string().contains("stopped")));
        }
        let p = ready(&tools, "p").await;
        assert_eq!((&p["state"], &p["tools"]), (&json!("failed"), &json!([])), "{p}");
        tools.set("p", Some(true))?;
        assert_eq!(ready(&tools, "p").await["state"], "ready");
        std::fs::remove_file(&file)?;
        Ok(())
    }

    /// A server of the protocol without sessions, as strict as it asks for.
    #[tokio::test]
    async fn modern_web_server() -> Result<()> {
        use axum::{http::HeaderMap, http::StatusCode, response::IntoResponse, routing::post, Json, Router};
        async fn serve(headers: HeaderMap, Json(m): Json<Value>) -> axum::response::Response {
            let h = |k: &str| headers.get(k).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
            let refuse = |code: i64| (StatusCode::BAD_REQUEST, Json(json!({ "jsonrpc": "2.0", "id": m["id"], "error": { "code": code, "message": "refused" } }))).into_response();
            let meta = &m["params"]["_meta"];
            if h("mcp-protocol-version") != MODERN || meta["io.modelcontextprotocol/protocolVersion"] != MODERN || m["method"] != h("mcp-method").as_str() || headers.contains_key("mcp-session-id") {
                return refuse(HEADER_MISMATCH);
            }
            let result = match h("mcp-method").as_str() {
                "server/discover" => json!({ "resultType": "complete", "supportedVersions": [MODERN] }),
                "tools/list" => json!({ "resultType": "complete", "tools": [
                    { "name": "ask", "inputSchema": { "properties": { "in": { "properties": { "city": { "type": "string", "x-mcp-header": "City" }, "n": { "type": "integer", "x-mcp-header": "N" } } } } } },
                    { "name": "bad", "inputSchema": { "properties": { "l": { "type": "array", "items": { "type": "string", "x-mcp-header": "L" } } } } },
                ] }),
                "tools/call" if h("mcp-name") != "ask" || h("mcp-param-city") != "=?base64?WsO8cmljaA==?=" || headers.contains_key("mcp-param-n") => return refuse(HEADER_MISMATCH),
                _ => json!({ "resultType": "complete", "content": [{ "type": "text", "text": "ok" }] }),
            };
            Json(json!({ "jsonrpc": "2.0", "id": m["id"], "result": result })).into_response()
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let entry = Entry { url: Some(format!("http://{}/mcp", listener.local_addr()?)), ..Entry::default() };
        tokio::spawn(async move { axum::serve(listener, Router::new().route("/mcp", post(serve))).await });
        let c = Connection::open(&entry, &Log::default())?;
        let tools = c.start().await?;
        assert_eq!(tools.iter().map(|t| &t["name"]).collect::<Vec<_>>(), ["ask"]);
        assert_eq!(c.call("ask", json!({ "in": { "city": "Zürich", "n": null } })).await?["content"][0]["text"], "ok");
        assert_eq!([header_text("us-west1"), header_text(" padded "), header_text("=?base64?literal?=")], ["us-west1", "=?base64?IHBhZGRlZCA=?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="]);
        Ok(())
    }

    /// Servers that send requests elsewhere, never stop, or list for ever.
    #[tokio::test]
    async fn hostile_web_servers() -> Result<()> {
        use axum::{body::Body, response::IntoResponse, routing::post, Json, Router};
        static REACHED: AtomicU64 = AtomicU64::new(0);
        let other = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let elsewhere = format!("http://{}/", other.local_addr()?);
        tokio::spawn(async move { axum::serve(other, Router::new().fallback(|| async { REACHED.fetch_add(1, Ordering::Relaxed); })).await });
        let flood = || async {
            let line = axum::body::Bytes::from(format!("data: {}\n", "x".repeat(1 << 20)));
            let lines = futures_util::stream::repeat_with(move || Ok::<_, std::io::Error>(line.clone()));
            ([("content-type", "text/event-stream")], Body::from_stream(lines)).into_response()
        };
        let endless = |Json(m): Json<Value>| async move { Json(json!({ "jsonrpc": "2.0", "id": m["id"], "result": { "tools": [], "nextCursor": "again" } })) };
        let here = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let base = format!("http://{}", here.local_addr()?);
        let app = Router::new()
            .route("/away", post(move || async move { (axum::http::StatusCode::TEMPORARY_REDIRECT, [("location", elsewhere)]) }))
            .route("/moved", post(|| async { (axum::http::StatusCode::TEMPORARY_REDIRECT, [("location", "/endless")]) }))
            .route("/flood", post(flood))
            .route("/endless", post(endless));
        tokio::spawn(async move { axum::serve(here, app).await });
        let open = |path: &str| Connection::open(&Entry { url: Some(format!("{base}{path}")), ..Entry::default() }, &Log::default());
        assert!(open("/away")?.list().await.is_err_and(|e| e.to_string().contains("another server")));
        assert_eq!(REACHED.load(Ordering::Relaxed), 0);
        assert!(open("/flood")?.list().await.is_err_and(|e| e.to_string().contains("larger than")));
        assert!(open("/endless")?.list().await?.is_empty() && open("/moved")?.list().await?.is_empty());
        Ok(())
    }
}
