//! `llm list`, `llm rm` and `llm search`.

use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;

use llm_cli::models;

#[derive(clap::Args, Debug)]
pub struct Folders {
    /// Folder with models. Repeatable. Default: `models` here if it exists,
    /// else the user's data folder.
    #[arg(long = "models-dir")]
    pub models_dirs: Vec<PathBuf>,
}

#[derive(clap::Args, Debug)]
pub struct RmArgs {
    /// Name of the model, as `llm list` shows it.
    pub model: String,

    /// Do not ask first.
    #[arg(short, long)]
    pub yes: bool,

    #[command(flatten)]
    pub folders: Folders,
}

fn size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 { format!("{:.2} GB", bytes as f64 / 1e9) } else { format!("{:.0} MB", bytes as f64 / 1e6) }
}

pub fn list(folders: Folders) -> anyhow::Result<()> {
    let dirs = models::folders(folders.models_dirs)?;
    let (found, adapters) = (models::list(&dirs), models::adapters(&dirs));
    if found.is_empty() {
        println!("No models in {}. `llm pull` downloads one.", dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "));
    }
    for m in found {
        println!("{:>9}  {:<12} {}{}  ({})", size(m.bytes), m.format, m.name, if m.images { "  [images]" } else { "" }.to_string() + &if m.missing > 0 { format!("  [{} files missing]", m.missing) } else { String::new() }, m.path.display());
    }
    for (name, path) in adapters {
        println!("{:>9}  {:<12} {name}  ({})", "", "adapter", path.display());
    }
    Ok(())
}

pub fn rm(args: RmArgs) -> anyhow::Result<()> {
    let dirs = models::folders(args.folders.models_dirs)?;
    let model = models::find(&dirs, &args.model)?;
    if !args.yes {
        anyhow::ensure!(std::io::stdin().is_terminal(), "pass --yes to delete without being asked");
        print!("Delete {} ({}) at {}? [y/N] ", model.name, size(model.bytes), model.path.display());
        std::io::stdout().flush()?;
        let mut answer = String::new();
        std::io::stdin().lock().read_line(&mut answer)?;
        if !matches!(answer.trim(), "y" | "Y" | "yes") {
            println!("Kept.");
            return Ok(());
        }
    }
    println!("Deleted {}, {} freed", model.name, size(models::remove(&dirs, &model)?));
    Ok(())
}

pub async fn search(text: &str) -> anyhow::Result<()> {
    let found = llm_cli::ui::search_hub(&reqwest::Client::new(), text).await?;
    for m in &found {
        println!("{:>10}  {}", m["downloads"].as_u64().unwrap_or(0), m["repo"].as_str().unwrap_or("?"));
    }
    println!("{}", if found.is_empty() { "Nothing found." } else { "\nDownloads, repository. `llm pull REPOSITORY` downloads one." });
    Ok(())
}
