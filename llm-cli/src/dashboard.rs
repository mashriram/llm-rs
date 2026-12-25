//! Live dashboard: one terminal screen, drawn from the `/metrics` text.
//!
//! `llm dashboard` shows it in a terminal, for any reachable server. The
//! server also shows it in a browser at `/dashboard`: the same screen, drawn
//! on the server and sent as HTML once a second.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use ratatui::backend::TestBackend;
use ratatui::buffer::{Buffer, Cell};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Gauge, Paragraph, Sparkline};
use ratatui::{Frame, Terminal};
use serde::Deserialize;

/// Seconds of history kept.
const KEEP: usize = 600;

/// One reading of the metrics endpoint.
#[derive(Default, Clone)]
struct Sample {
    values: HashMap<String, f64>,
    model: String,
    /// `(upper bound in seconds, requests at or below it)`
    first_token: Vec<(f64, f64)>,
}

impl Sample {
    fn parse(text: &str) -> Self {
        let mut s = Self::default();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let Some((name, value)) = line.rsplit_once(' ') else { continue };
            let Ok(value) = value.parse::<f64>() else { continue };
            let label = |key: &str| name.split_once(key).and_then(|(_, r)| r.split_once('"')).map(|(v, _)| v);
            if let Some(m) = name.starts_with("llm_info").then(|| label("model=\"")).flatten() {
                s.model = m.to_string();
            } else if name.starts_with("llm_time_to_first_token_seconds_bucket") {
                let bound = label("le=\"").map(|b| b.parse().unwrap_or(f64::INFINITY));
                s.first_token.extend(bound.map(|b| (b, value)));
            } else {
                s.values.insert(name.to_string(), value);
            }
        }
        s
    }

    fn get(&self, name: &str) -> f64 {
        self.values.get(name).copied().unwrap_or(0.0)
    }

    /// The first-token time `q` of all requests stayed below, to the
    /// histogram's resolution.
    fn first_token_quantile(&self, q: f64) -> Option<f64> {
        let total = self.first_token.last()?.1;
        self.first_token.iter().find(|(_, n)| total > 0.0 && *n >= q * total).map(|(b, _)| *b)
    }
}

/// The readings behind the screen.
#[derive(Default)]
pub struct History {
    last: Option<(Instant, Sample)>,
    generated: VecDeque<u64>,
    prompt: VecDeque<u64>,
    running: VecDeque<u64>,
    lost: Option<String>,
}

impl History {
    pub fn push(&mut self, metrics: &str, at: Instant) {
        let now = Sample::parse(metrics);
        if let Some((before, old)) = &self.last {
            let secs = at.duration_since(*before).as_secs_f64().max(1e-3);
            let rate = |name: &str| ((now.get(name) - old.get(name)).max(0.0) / secs).round() as u64;
            for (series, v) in [
                (&mut self.generated, rate("llm_tokens_generated_total")),
                (&mut self.prompt, rate("llm_prompt_tokens_total")),
                (&mut self.running, now.get("llm_requests_running") as u64),
            ] {
                series.push_back(v);
                if series.len() > KEEP {
                    series.pop_front();
                }
            }
        }
        self.last = Some((at, now));
        self.lost = None;
    }

    fn lose(&mut self, why: String) {
        self.lost = Some(why);
    }
}

fn mib(bytes: f64) -> String {
    if bytes >= 1024f64.powi(3) {
        format!("{:.2} GB", bytes / 1024f64.powi(3))
    } else {
        format!("{:.0} MB", bytes / 1024f64.powi(2))
    }
}

fn graph(f: &mut Frame<'_>, area: Rect, title: &str, unit: &str, series: &VecDeque<u64>, color: Color) {
    let fits = area.width.saturating_sub(2) as usize;
    let shown: Vec<u64> = series.iter().skip(series.len().saturating_sub(fits)).copied().collect();
    let peak = shown.iter().max().copied().unwrap_or(0);
    let title = Line::from(vec![
        Span::from(format!(" {title} ")).bold(),
        Span::from(format!("{} {unit}", series.back().copied().unwrap_or(0))).fg(color).bold(),
        Span::from(format!("  peak {peak} ")).dark_gray(),
    ]);
    let bars = Sparkline::default().block(Block::bordered().border_style(Style::new().dark_gray()).title(title)).data(shown).max(peak.max(1));
    f.render_widget(bars.style(Style::new().fg(color)), area);
}

/// Draws the whole screen.
pub fn draw(f: &mut Frame<'_>, h: &History) {
    let empty = Sample::default();
    let s = h.last.as_ref().map_or(&empty, |(_, s)| s);
    let [head, tokens, mid, cache, foot] =
        Layout::vertical([Constraint::Length(1), Constraint::Min(5), Constraint::Percentage(30), Constraint::Length(3), Constraint::Length(7)]).areas(f.area());

    let alive = h.lost.is_none() && s.get("llm_engine_alive") > 0.0;
    let up = s.get("llm_uptime_seconds") as u64;
    let state = match (&h.lost, h.last.is_some()) {
        (Some(why), _) => Span::from(format!(" {why} ")).white().on_red(),
        (None, false) => Span::from(" waiting ").black().on_yellow(),
        _ if alive => Span::from(" running ").black().on_green(),
        _ => Span::from(" engine stopped ").white().on_red(),
    };
    f.render_widget(
        Line::from(vec![" llm-rs ".bold(), state, format!("  {}", s.model).cyan(), format!("  up {}:{:02}:{:02}", up / 3600, up / 60 % 60, up % 60).dark_gray()]),
        head,
    );
    graph(f, tokens, "Generated", "tok/s", &h.generated, Color::Green);
    let [prompt, running] = Layout::horizontal([Constraint::Percentage(50); 2]).areas(mid);
    graph(f, prompt, "Prompt", "tok/s", &h.prompt, Color::Cyan);
    graph(f, running, "Running", "requests", &h.running, Color::Magenta);

    let (used, cached, capacity) = (s.get("llm_kv_blocks_used"), s.get("llm_prefix_cache_blocks"), s.get("llm_kv_blocks_capacity").max(1.0));
    let share = (used / capacity).clamp(0.0, 1.0);
    f.render_widget(
        Gauge::default()
            .block(Block::bordered().border_style(Style::new().dark_gray()).title(" KV cache ".bold()))
            .gauge_style(Style::new().fg(if share > 0.9 { Color::Red } else { Color::Blue }))
            .ratio(share)
            .label(format!("{used:.0} of {capacity:.0} blocks, {cached:.0} of them reusable prefixes")),
        cache,
    );

    let row = |name: &str, value: String| Line::from(vec![Span::from(format!(" {name:<18}")).dark_gray(), Span::from(value).bold()]);
    let panel = |title: &'static str, rows: Vec<Line<'static>>| {
        Paragraph::new(rows).block(Block::bordered().border_style(Style::new().dark_gray()).title(Span::from(title).bold()))
    };
    let [a, b, c] = Layout::horizontal([Constraint::Ratio(1, 3); 3]).areas(foot);
    let errors = s.get("llm_errors_total");
    let mut requests = vec![
        row("running", format!("{:.0}", s.get("llm_requests_running"))),
        row("waiting", format!("{:.0}", s.get("llm_requests_waiting"))),
        row("received", format!("{:.0}", s.get("llm_requests_total"))),
        row("errors", format!("{errors:.0}")),
    ];
    if errors > 0.0 {
        requests[3] = std::mem::take(&mut requests[3]).red();
    }
    f.render_widget(panel(" Requests ", requests), a);
    let seconds = |q: f64| match s.first_token_quantile(q) {
        Some(b) if b.is_finite() => format!("under {b} s"),
        Some(_) => "over 60 s".to_string(),
        None => "-".to_string(),
    };
    let seen = s.get("llm_prompt_tokens_total");
    let hit = if seen > 0.0 { 100.0 * s.get("llm_prompt_tokens_cached_total") / seen } else { 0.0 };
    f.render_widget(
        panel(" First token ", vec![row("half of requests", seconds(0.5)), row("95 of 100", seconds(0.95)), row("prefix reuse", format!("{hit:.0}% of prompt"))]),
        b,
    );
    let or_dash = |name: &str| s.values.get(name).map_or("-".to_string(), |&v| mib(v));
    f.render_widget(
        panel(
            " Memory ",
            vec![
                row("GPU in use", or_dash("llm_device_memory_used_bytes")),
                row("GPU reserved", or_dash("llm_device_memory_reserved_bytes")),
                row("private RAM", or_dash("llm_process_private_memory_bytes")),
            ],
        ),
        c,
    );
}

fn css(c: Color) -> Option<&'static str> {
    Some(match c {
        Color::Black => "#0d1117",
        Color::Red => "#ff7b72",
        Color::Green => "#3fb950",
        Color::Yellow => "#d29922",
        Color::Blue => "#58a6ff",
        Color::Magenta => "#bc8cff",
        Color::Cyan => "#39c5cf",
        Color::DarkGray => "#7d8590",
        Color::White => "#ffffff",
        _ => return None,
    })
}

/// A drawn screen as HTML. Runs of one style get their exact width, so a
/// browser font that lacks a glyph cannot shift what follows it.
fn html(buffer: &Buffer) -> String {
    let look = |c: &Cell| {
        let (fg, bg) = if c.modifier.contains(Modifier::REVERSED) { (c.bg, c.fg) } else { (c.fg, c.bg) };
        (css(fg), css(bg), c.modifier.contains(Modifier::BOLD))
    };
    let mut out = String::new();
    for row in buffer.content().chunks(buffer.area.width.max(1) as usize) {
        out.push_str("<div>");
        for run in row.chunk_by(|a, b| look(a) == look(b)) {
            let (fg, bg, bold) = look(&run[0]);
            out.push_str(&format!("<span style=\"width:{}ch", run.len()));
            if let Some(c) = fg {
                out.push_str(&format!(";color:{c}"));
            }
            if let Some(c) = bg {
                out.push_str(&format!(";background:{c}"));
            }
            out.push_str(if bold { ";font-weight:bold\">" } else { "\">" });
            for cell in run {
                match cell.symbol() {
                    "&" => out.push_str("&amp;"),
                    "<" => out.push_str("&lt;"),
                    ">" => out.push_str("&gt;"),
                    s => out.push_str(s),
                }
            }
            out.push_str("</span>");
        }
        out.push_str("</div>");
    }
    out
}

/// The screen at a size, as HTML.
pub fn page_frame(h: &History, cols: u16, rows: u16) -> anyhow::Result<String> {
    let mut t = Terminal::new(TestBackend::new(cols.clamp(40, 300), rows.clamp(20, 120)))?;
    t.draw(|f| draw(f, h))?;
    Ok(html(t.backend().buffer()))
}

const PAGE: &str = r##"<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>llm-rs dashboard</title>
<style>html,body{margin:0;height:100%;background:#0d1117;color:#e6edf3;overflow:hidden}
#s,#m{font:14px/18px ui-monospace,"DejaVu Sans Mono",Menlo,Consolas,monospace;white-space:pre}
#s{padding:8px}#s div{height:18px}#s span{display:inline-block;height:18px;overflow:hidden;vertical-align:top}
#m{position:absolute;visibility:hidden}#e{position:fixed;bottom:0;left:0;right:0;padding:8px;background:#ff7b72;color:#0d1117;font-family:sans-serif}</style>
<div id="s" aria-label="Live server metrics"></div><span id="m">0000000000</span><div id="e" role="alert" hidden>The server does not answer. Showing the last reading.</div>
<script>const s=document.getElementById("s"),m=document.getElementById("m"),e=document.getElementById("e");
async function tick(){const c=Math.floor((innerWidth-16)/(m.getBoundingClientRect().width/10)),r=Math.floor((innerHeight-16)/18);
try{const a=await fetch(`/dashboard/frame?cols=${c}&rows=${r}`,{signal:AbortSignal.timeout(5000)});if(!a.ok)throw 0;s.innerHTML=await a.text();e.hidden=true}catch{e.hidden=false}
setTimeout(tick,1000)}tick();addEventListener("resize",()=>{});</script></html>"##;

pub type Shared = Arc<Mutex<History>>;

/// Reads the metrics once a second for as long as the returned history (or a
/// clone of it, held by the router) is alive.
pub fn sample(read: impl Fn() -> Option<String> + Send + 'static) -> Shared {
    let history = Shared::default();
    let weak = Arc::downgrade(&history);
    if let Ok(rt) = tokio::runtime::Handle::try_current() {
        rt.spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let (Some(h), Some(text)) = (weak.upgrade(), read()) else { break };
                h.lock().push(&text, Instant::now());
            }
        });
    }
    history
}

#[derive(Deserialize)]
pub struct Size {
    cols: Option<u16>,
    rows: Option<u16>,
}

pub async fn page() -> axum::response::Html<&'static str> {
    axum::response::Html(PAGE)
}

pub async fn frame(
    axum::Extension(history): axum::Extension<Shared>,
    axum::extract::Query(size): axum::extract::Query<Size>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let drawn = page_frame(&history.lock(), size.cols.unwrap_or(120), size.rows.unwrap_or(36));
    match drawn {
        Ok(html) => axum::response::Html(html).into_response(),
        Err(e) => (axum::http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

/// Shows a server's dashboard in this terminal until `q` or Ctrl-C.
pub async fn run_terminal(url: &str, key: Option<&str>) -> anyhow::Result<()> {
    use ratatui::crossterm::event::{poll, read, Event, KeyCode, KeyModifiers};
    let client = reqwest::Client::builder().timeout(Duration::from_secs(5)).build()?;
    let target = format!("{}/metrics", url.trim_end_matches('/'));
    let mut history = History::default();
    let mut terminal = ratatui::try_init()?;
    let result = async {
        loop {
            let started = Instant::now();
            let mut ask = client.get(&target);
            if let Some(key) = key {
                ask = ask.bearer_auth(key);
            }
            let got = async { ask.send().await?.error_for_status()?.text().await }.await;
            match got {
                Ok(text) => history.push(&text, Instant::now()),
                Err(e) if e.status() == Some(reqwest::StatusCode::UNAUTHORIZED) => history.lose(format!("{url} needs its key: --api-key")),
                Err(_) => history.lose(format!("no answer from {url}")),
            }
            terminal.draw(|f| draw(f, &history))?;
            while let Some(left) = Duration::from_secs(1).checked_sub(started.elapsed()) {
                if !tokio::task::block_in_place(|| poll(left))? {
                    break;
                }
                match read()? {
                    Event::Key(k) if matches!(k.code, KeyCode::Char('q') | KeyCode::Esc) => return Ok(()),
                    Event::Key(k) if k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
                    Event::Resize(..) => {
                        terminal.draw(|f| draw(f, &history))?;
                    }
                    _ => {}
                }
            }
        }
    }
    .await;
    ratatui::try_restore()?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(tokens: u64) -> String {
        format!(
            "# HELP x y\nllm_info{{model=\"a<b>.gguf\"}} 1\nllm_engine_alive 1\nllm_tokens_generated_total {tokens}\nllm_kv_blocks_used 50\nllm_kv_blocks_capacity 200\n\
             llm_device_memory_used_bytes 3221225472\nllm_time_to_first_token_seconds_bucket{{le=\"0.1\"}} 6\nllm_time_to_first_token_seconds_bucket{{le=\"1\"}} 9\n\
             llm_time_to_first_token_seconds_bucket{{le=\"+Inf\"}} 10\nnonsense\n"
        )
    }

    #[test]
    fn rates_and_quantiles_come_from_the_metrics_text() {
        let (mut h, t) = (History::default(), Instant::now());
        h.push(&text(100), t);
        h.push(&text(300), t + Duration::from_secs(2));
        assert_eq!(h.generated, [100]);
        let s = Sample::parse(&text(1));
        assert_eq!((s.first_token_quantile(0.5), s.first_token_quantile(0.9)), (Some(0.1), Some(1.0)));
        assert_eq!(s.first_token_quantile(0.95), Some(f64::INFINITY));
        assert_eq!(Sample::default().first_token_quantile(0.5), None);
        h.push(&text(0), t + Duration::from_secs(3)); // a restarted server
        assert_eq!(h.generated, [100, 0]);
    }

    #[test]
    fn the_page_shows_values_and_escapes_names() -> anyhow::Result<()> {
        let mut h = History::default();
        h.push(&text(5), Instant::now());
        let page = page_frame(&h, 120, 36)?;
        assert_eq!(page.matches("<div>").count(), 36);
        for want in ["a&lt;b&gt;.gguf", "running", "50 of 200 blocks", "3.00 GB", "under 0.1 s"] {
            assert!(page.contains(want), "{want} is missing");
        }
        // Any size a browser asks for, and nothing read yet.
        for (c, r) in [(0, 0), (40, 20), (u16::MAX, u16::MAX)] {
            page_frame(&h, c, r)?;
            page_frame(&History::default(), c, r)?;
        }
        Ok(())
    }
}
