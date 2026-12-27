//! Models and adapters on this computer: where they are, what is there,
//! finding one by name and deleting one. The commands and the web page share
//! this, so both see the same.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;

/// The user's folder for models, chats and settings.
pub fn data_dir() -> Result<PathBuf> {
    let set = |v: &str| std::env::var_os(v).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = set("XDG_DATA_HOME").or_else(|| set("LOCALAPPDATA")).or_else(|| set("HOME").map(|h| h.join(".local/share")));
    match base {
        Some(b) => Ok(b.join("llm-rs")),
        None => bail!("no data folder found; name the folders with --chats and --models-dir"),
    }
}

/// `given`, or `models` here if it exists, or the one in the user's folder.
/// Downloads go to the first.
pub fn folders(given: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    Ok(match given {
        given if !given.is_empty() => given,
        _ if Path::new("models").is_dir() => vec!["models".into()],
        _ => vec![data_dir()?.join("models")],
    })
}

#[derive(Serialize, Debug)]
pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub format: &'static str,
    pub bytes: u64,
    /// Whether files for reading images are there: a projector next to a GGUF
    /// file, or a vision part in the `config.json`.
    pub images: bool,
    /// Files of a split model that are not there.
    pub missing: usize,
}

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

pub fn is_weights(name: &str) -> bool {
    let name = name.to_lowercase();
    name.ends_with(".safetensors") && !name.contains(".ir.") && !name.starts_with("adapter_")
}

pub fn is_gguf(name: &str) -> bool {
    let name = name.to_lowercase();
    name.ends_with(".gguf") && !name.contains("mmproj")
}

/// The files of a split model are one model: its name, and `Some((number,
/// count))` for a file of one.
pub fn whole_of(name: &str) -> (String, Option<(usize, usize)>) {
    match llm_core::loader::gguf_map::split_name(name) {
        Some((front, number, count)) => (format!("{front}.gguf"), Some((number, count))),
        None => (name.to_string(), None),
    }
}

/// Names the repository a folder was downloaded from: another owner's may have
/// the same name.
pub const ORIGIN: &str = ".llm-rs-repo";

/// `owner/name` as the hub allows it; also keeps options out of commands and
/// other paths out of URLs.
pub fn valid_repo(repo: &str) -> bool {
    let part = |p: &str| !p.is_empty() && !p.starts_with(['-', '.']) && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    repo.split_once('/').is_some_and(|(a, b)| part(a) && part(b))
}

/// Whether a download is writing this unfinished file now. It holds a lock.
fn being_written(part: &Path) -> bool {
    std::fs::File::open(part).is_ok_and(|f| matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock)))
}

/// Models in `dir` and the directories directly inside it: GGUF files, and
/// directories with a `config.json` and safetensors files.
fn models_in(dir: &Path, depth: usize, out: &mut Vec<Model>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let (mut weights, mut has_config) = (0u64, false);
    // Split models by name and number of files.
    let mut split: std::collections::BTreeMap<(String, usize), Vec<(PathBuf, u64)>> = Default::default();
    for path in entries.flatten().map(|e| e.path()) {
        let name = name_of(&path);
        if path.is_dir() {
            if depth > 0 {
                models_in(&path, depth - 1, out);
            }
            continue;
        }
        let bytes = path.metadata().map_or(0, |m| m.len());
        if let (true, (whole, Some((_, count)))) = (is_gguf(&name), whole_of(&name)) {
            split.entry((whole, count)).or_default().push((path, bytes));
        } else if is_gguf(&name) {
            let images = llm_core::backends::candle::find_mmproj_path(&path).is_some();
            out.push(Model { name, path, format: "GGUF", bytes, images, missing: 0 });
        } else if is_weights(&name) {
            weights += bytes;
        } else if name == "config.json" {
            has_config = true;
        }
    }
    for ((name, count), mut files) in split {
        files.sort();
        let (bytes, missing) = (files.iter().map(|f| f.1).sum(), count.saturating_sub(files.len()));
        let path = files.swap_remove(0).0;
        let images = llm_core::backends::candle::find_mmproj_path(&path).is_some();
        out.push(Model { name, path, format: "GGUF", bytes, images, missing });
    }
    if has_config && weights > 0 {
        let config = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
        let images = config.contains("\"vision_config\"");
        out.push(Model { name: name_of(dir), path: dir.to_path_buf(), format: "safetensors", bytes: weights, images, missing: 0 });
    }
}

pub fn list(dirs: &[PathBuf]) -> Vec<Model> {
    let mut out = Vec::new();
    for d in dirs {
        models_in(d, 1, &mut out);
    }
    out.sort_by_key(|m| m.name.to_lowercase());
    out
}

/// Fine-tuning adapters in `dirs`: directories with an `adapter_config.json`.
pub fn adapters(dirs: &[PathBuf]) -> Vec<(String, PathBuf)> {
    let inside = dirs.iter().filter_map(|d| std::fs::read_dir(d).ok()).flatten().flatten().map(|e| e.path());
    let mut out: Vec<_> = inside.filter(|p| p.join("adapter_config.json").is_file()).map(|p| (name_of(&p), p)).collect();
    out.sort();
    out
}

/// The model called `name`: by its file or folder name, with or without
/// `.gguf`, or the name of the folder a single GGUF file is in.
pub fn find(dirs: &[PathBuf], name: &str) -> Result<Model> {
    let same = |a: &str| a.eq_ignore_ascii_case(name) || a.to_lowercase().strip_suffix(".gguf").is_some_and(|a| a == name.to_lowercase());
    let folder = |m: &Model| m.path.parent().is_some_and(|p| same(&name_of(p)));
    let (mut exact, others): (Vec<_>, Vec<_>) = list(dirs).into_iter().partition(|m| same(&m.name));
    let mut near: Vec<_> = others.into_iter().filter(folder).collect();
    let found = if exact.is_empty() { &mut near } else { &mut exact };
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => bail!("no model called {name:?}; `llm list` shows those on this computer and `llm pull` downloads one"),
        _ => bail!("{name:?} could be {}; give the whole name or the path", found.iter().map(|m| m.path.display().to_string()).collect::<Vec<_>>().join(" or ")),
    }
}

/// `given` as a path if there is something, else the model of that name. A
/// folder without safetensors stands for the GGUF file in it.
pub fn resolve(given: &str) -> Result<String> {
    let path = Path::new(given);
    if path.is_dir() {
        let files: Vec<_> = std::fs::read_dir(path)?.flatten().map(|e| e.path()).collect();
        let mut ggufs: Vec<_> = files.iter().filter(|p| is_gguf(&name_of(p))).collect();
        ggufs.sort();
        // Any file of a split model stands for all.
        ggufs.dedup_by_key(|p| whole_of(&name_of(p)).0);
        let mut ggufs: Vec<_> = ggufs.iter().map(|p| p.display().to_string()).collect();
        if ggufs.is_empty() || files.iter().any(|p| is_weights(&name_of(p))) {
            return Ok(given.to_string());
        }
        if ggufs.len() == 1 {
            return Ok(ggufs.remove(0));
        }
        bail!("{given} holds several models; give one of them: {}", ggufs.join(", "));
    }
    if path.exists() {
        return Ok(given.to_string());
    }
    Ok(find(&folders(Vec::new())?, given)?.path.to_string_lossy().to_string())
}

/// `NAME[=WEIGHT]` or `PATH[=WEIGHT]` of a fine-tuning adapter on this computer.
fn adapter_spec(spec: &str, known: &[(String, PathBuf)]) -> Result<(PathBuf, f32)> {
    let weighted = spec.rsplit_once('=').and_then(|(a, w)| Some((a, w.parse::<f32>().ok()?)));
    let (given, weight) = weighted.filter(|_| !Path::new(spec).exists()).unwrap_or((spec, 1.0));
    if Path::new(given).exists() {
        return Ok((given.into(), weight));
    }
    match known.iter().find(|(name, _)| name == given) {
        Some((_, path)) => Ok((path.clone(), weight)),
        None => bail!("no adapter called {given:?}; `llm list` shows those on this computer"),
    }
}

/// Loads the adapters of `--adapter` options and blends them.
pub async fn load_adapters(engine: &std::sync::Arc<llm_scheduler::engine::ServingEngine>, specs: &[String]) -> Result<llm_core::adapter::AdapterMix> {
    if specs.is_empty() {
        return Ok(Default::default());
    }
    let known = adapters(&folders(Vec::new())?);
    let parts = specs.iter().map(|s| adapter_spec(s, &known)).collect::<Result<Vec<_>>>()?;
    let engine = engine.clone();
    tokio::task::spawn_blocking(move || {
        let mut mix = Vec::new();
        for (id, (path, weight)) in (1..).zip(parts) {
            engine.load_adapter(id, path)?;
            mix.push((id, weight));
        }
        let mix = llm_core::adapter::AdapterMix::new(mix)?;
        engine.check_adapters(&mix)?;
        Ok(mix)
    })
    .await?
}

/// Files that come with a model when it is downloaded.
fn comes_along(name: &str) -> bool {
    const NAMES: &[&str] = &[
        "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "merges.txt", "config.json",
        "generation_config.json", "special_tokens_map.json", "added_tokens.json", "preprocessor_config.json",
        "processor_config.json", "chat_template.jinja", "chat_template.json", "model.safetensors.index.json",
    ];
    let low = name.to_lowercase();
    NAMES.contains(&name) || name == ORIGIN || low.starts_with("graph.ir.") || low.ends_with(".part") || (low.contains("mmproj") && low.ends_with(".gguf"))
}

/// Deletes a model and, once no other is left in its folder, the files that
/// came with it. Files this program does not know stay, and so do the files
/// behind a link. Returns the bytes freed.
pub fn remove(dirs: &[PathBuf], model: &Model) -> Result<u64> {
    let gguf = model.format == "GGUF";
    let folder = if gguf { model.path.parent().unwrap_or(Path::new(".")) } else { &model.path };
    let top = dirs.iter().any(|d| d == folder);
    if folder.is_symlink() && !top {
        std::fs::remove_file(folder).with_context(|| format!("cannot remove the link {}", folder.display()))?;
        return Ok(0);
    }
    let files: Vec<PathBuf> = std::fs::read_dir(folder)?.flatten().map(|e| e.path()).filter(|p| !p.is_dir()).collect();
    let (whole, part) = whole_of(&name_of(&model.path));
    let of_split = |name: &str| part.is_some() && whole_of(name).0 == whole && whole_of(name).1.map(|p| p.1) == part.map(|p| p.1);
    let mine = |p: &Path| if gguf { p == model.path || of_split(&name_of(p)) } else { is_weights(&name_of(p)) };
    let running: Vec<_> = files.iter().filter(|p| being_written(p)).filter_map(|p| Some(name_of(p).strip_suffix(".part")?.to_string())).collect();
    let busy = !running.is_empty();
    ensure!(!(if gguf { running.iter().any(|n| of_split(n)) } else { busy }), "{} is still being downloaded; cancel that first", model.name);
    // Files of the top folder belong to every model in it, and those next to a
    // running download to the model that is coming.
    let last = !top && !busy && !files.iter().any(|p| !mine(p) && (is_gguf(&name_of(p)) || is_weights(&name_of(p))));
    let (mut freed, mut gone) = (0, 0);
    for p in files.iter().filter(|p| mine(p) || (last && comes_along(&name_of(p)))) {
        let bytes = p.symlink_metadata().map_or(0, |m| m.len());
        std::fs::remove_file(p).with_context(|| format!("cannot delete {}", p.display()))?;
        (freed, gone) = (freed + bytes, gone + 1);
    }
    ensure!(gone > 0, "nothing to delete at {}", model.path.display());
    if last {
        std::fs::remove_dir(folder).ok(); // only if empty
    }
    Ok(freed)
}

/// How answers are drawn when a request does not say.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { temperature: 0.7, top_p: 0.9, top_k: 40, repetition_penalty: 1.0 }
    }
}

impl Sampling {
    /// What the model's makers recommend in its `generation_config.json`,
    /// where they say something usable.
    pub fn of(model: &Path) -> Self {
        let dir = if model.is_dir() { Some(model) } else { model.parent() };
        let text = dir.and_then(|d| std::fs::read_to_string(d.join("generation_config.json")).ok()).unwrap_or_default();
        let config: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        let number = |key: &str, fits: fn(f64) -> bool| config[key].as_f64().filter(|v| fits(*v)).map(|v| v as f32);
        let base = Self::default();
        Self {
            temperature: number("temperature", |v| (0.0..=2.0).contains(&v)).unwrap_or(base.temperature),
            top_p: number("top_p", |v| v > 0.0 && v <= 1.0).unwrap_or(base.top_p),
            top_k: config["top_k"].as_u64().and_then(|v| usize::try_from(v).ok()).unwrap_or(base.top_k),
            repetition_penalty: number("repetition_penalty", |v| v > 0.0 && v <= 2.0).unwrap_or(base.repetition_penalty),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str, files: &[&str]) -> Result<PathBuf> {
        let d = std::env::temp_dir().join(format!("llm_{name}_{}", std::process::id()));
        for f in files {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().context("no parent")?)?;
            std::fs::write(p, "12345")?;
        }
        Ok(d)
    }

    #[test]
    fn models_are_files_and_folders() -> Result<()> {
        let files = ["a.gguf", "mmproj-a.gguf", "hf/config.json", "hf/model.safetensors", "hf/graph.ir.constants.safetensors", "ad/adapter_config.json", "ad/adapter_model.safetensors", "ad/config.json"];
        let d = at("models", &files)?;
        let dirs = [d.clone()];
        let got: Vec<_> = list(&dirs).into_iter().map(|m| (m.name, m.format, m.bytes)).collect();
        assert_eq!(got, [("a.gguf".into(), "GGUF", 5), ("hf".into(), "safetensors", 5)]);
        assert_eq!(adapters(&dirs), [("ad".to_string(), d.join("ad"))]);
        assert_eq!(find(&dirs, "A")?.name, "a.gguf");
        assert!(find(&dirs, "b").is_err());
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn pieces_are_told_from_whole_files() {
        assert_eq!(whole_of("d/x-q8_0-00001-of-00003.gguf"), ("d/x-q8_0.gguf".to_string(), Some((1, 3))));
        for whole in ["x-Q4_K_M.gguf", "one-of-two.gguf", "x-1-of-3.gguf", "x-00004-of-00003.gguf", "model-00001-of-00002.safetensors"] {
            assert_eq!(whole_of(whole), (whole.to_string(), None), "{whole}");
        }
    }

    #[test]
    fn a_folder_stands_for_its_only_gguf() -> Result<()> {
        let d = at("folder", &["one/a.gguf", "one/mmproj-a.gguf", "one/graph.ir.constants.safetensors", "two/a.gguf", "two/b.gguf", "hf/model.safetensors", "hf/a.gguf"])?;
        let get = |f: &str| resolve(&d.join(f).to_string_lossy());
        assert_eq!(Path::new(&get("one")?), d.join("one/a.gguf"));
        assert!(get("two").is_err_and(|e| e.to_string().contains("b.gguf")));
        assert_eq!(Path::new(&get("hf")?), d.join("hf"));
        assert_eq!(Path::new(&get("two/a.gguf")?), d.join("two/a.gguf"));
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn adapters_are_named_with_a_weight() -> Result<()> {
        let d = at("adapter", &["a=1/x", "b/x"])?;
        let known = [("legal".to_string(), PathBuf::from("/x/legal"))];
        let get = |s: &str| adapter_spec(s, &known);
        assert_eq!(get("legal")?, ("/x/legal".into(), 1.0));
        assert_eq!(get("legal=0.3")?, ("/x/legal".into(), 0.3));
        let (a, b) = (d.join("a=1"), d.join("b"));
        assert_eq!(get(&a.to_string_lossy())?, (a.clone(), 1.0));
        assert_eq!(get(&format!("{}=-0.5", b.display()))?, (b.clone(), -0.5));
        assert!(get("french").is_err());
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn a_split_model_is_one_model() -> Result<()> {
        let files = ["m/x-Q8-00002-of-00003.gguf", "m/x-Q8-00001-of-00003.gguf", "m/x-Q8-00003-of-00003.gguf", "m/x-Q8.gguf.part", "m/tokenizer.json", "two/y-00002-of-00002.gguf", "two/z.gguf"];
        let d = at("split", &files)?;
        let dirs = [d.clone()];
        let got: Vec<_> = list(&dirs).into_iter().map(|m| (m.name, m.bytes, m.missing)).collect();
        assert_eq!(got, [("x-Q8.gguf".to_string(), 15, 0), ("y.gguf".to_string(), 5, 1), ("z.gguf".to_string(), 5, 0)]);
        let first = d.join("m/x-Q8-00001-of-00003.gguf");
        assert_eq!(find(&dirs, "x-q8")?.path, first);
        assert_eq!(Path::new(&resolve(&d.join("m").to_string_lossy())?), first);
        assert!(resolve(&d.join("two").to_string_lossy()).is_err());
        assert_eq!(remove(&dirs, &find(&dirs, "x-Q8")?)?, 25);
        assert!(!d.join("m").exists());
        remove(&dirs, &find(&dirs, "y")?)?;
        assert!(!d.join("two/y-00002-of-00002.gguf").exists() && d.join("two/z.gguf").exists());
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn deleting_takes_the_model_and_nothing_else() -> Result<()> {
        let files = ["top.gguf", "tokenizer.json", "two/x-Q4.gguf", "two/x-Q8.gguf", "two/tokenizer.json", "two/mmproj-x.gguf", "hf/config.json", "hf/model.safetensors", "hf/notes.txt"];
        let d = at("remove", &files)?;
        let dirs = [d.clone()];
        let there = |f: &str| d.join(f).exists();
        assert!(find(&dirs, "two").is_err(), "two models are in that folder");
        assert_eq!(remove(&dirs, &find(&dirs, "x-q4")?)?, 5);
        assert!(!there("two/x-Q4.gguf") && there("two/x-Q8.gguf") && there("two/tokenizer.json"));
        assert_eq!(remove(&dirs, &find(&dirs, "two")?)?, 15);
        assert!(!there("two"));
        remove(&dirs, &find(&dirs, "hf")?)?;
        assert!(!there("hf/model.safetensors") && !there("hf/config.json") && there("hf/notes.txt"));
        remove(&dirs, &find(&dirs, "top")?)?;
        assert!(!there("top.gguf") && there("tokenizer.json"));
        // Another model is on its way into the folder.
        at("remove", &["busy/y-Q4.gguf", "busy/y-Q8.gguf.part", "busy/tokenizer.json", "st/config.json", "st/model.safetensors", "st/model-2.safetensors.part"])?;
        let locked = ["busy/y-Q8.gguf.part", "st/model-2.safetensors.part"].map(|f| std::fs::File::open(d.join(f)).and_then(|f| f.lock().map(|()| f)));
        remove(&dirs, &find(&dirs, "y-Q4")?)?;
        assert!(!there("busy/y-Q4.gguf") && there("busy/y-Q8.gguf.part") && there("busy/tokenizer.json"));
        assert!(remove(&dirs, &find(&dirs, "st")?).is_err() && there("st/model.safetensors"));
        drop(locked);
        // A process another test is just starting holds copies of the open
        // files, and with them the locks, until its own program runs.
        for _ in 0..500 {
            if !being_written(&d.join("st/model-2.safetensors.part")) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        remove(&dirs, &find(&dirs, "st")?)?;
        assert!(!there("st"), "an abandoned part goes with the model");
        #[cfg(unix)]
        {
            let real = at("real", &["m.gguf"])?;
            std::os::unix::fs::symlink(&real, d.join("link"))?;
            assert_eq!(remove(&dirs, &find(&dirs, "m")?)?, 0);
            assert!(!there("link") && real.join("m.gguf").exists());
            std::fs::remove_dir_all(&real)?;
        }
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn sampling_comes_from_the_model() -> Result<()> {
        let d = at("sampling", &["m.gguf"])?;
        assert_eq!(Sampling::of(&d.join("m.gguf")), Sampling::default());
        std::fs::write(d.join("generation_config.json"), "{\"temperature\": 0.6, \"top_k\": 20, \"top_p\": 7, \"repetition_penalty\": 1.05}")?;
        assert_eq!(Sampling::of(&d), Sampling { temperature: 0.6, top_p: 0.9, top_k: 20, repetition_penalty: 1.05 });
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }
}
