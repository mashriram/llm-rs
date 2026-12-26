//! `llm update`: puts the newest release in place of this program.
//!
//! The release's own `install.sh`, checked by its published SHA-256, does the
//! work: it checks the archive, starts the new program once and only then swaps
//! the two. A copy that a package manager looks after is left to it.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use sha2::Digest;

const RELEASES: &str = "https://github.com/mashriram/llm-rs/releases";
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");

#[derive(clap::Args, Debug)]
pub struct UpdateArgs {
    /// Only say whether there is a newer release
    #[arg(long, conflicts_with = "to")]
    check: bool,
    /// Install this release, also an older one, such as v2026.12.26
    #[arg(long, value_name = "VERSION")]
    to: Option<String>,
}

/// How this copy of the program got here.
#[derive(Debug, PartialEq)]
enum Install {
    /// By `install.sh`, under this folder.
    Script(PathBuf),
    /// By a `.deb`, `.rpm`, Arch or macOS package.
    Package,
    /// By `cargo build`.
    Source,
    /// Unpacked by hand, or the Windows installer.
    Other,
}

fn install_of(program: &Path) -> Install {
    let above = |n: usize| program.ancestors().nth(n);
    let named = |n: usize, name: &str| above(n).and_then(Path::file_name).is_some_and(|f| f == name);
    if program.starts_with("/usr/bin") || program == Path::new("/usr/local/bin/llm") {
        Install::Package
    } else if named(1, "llm-rs") && named(2, "lib") {
        above(3).map_or(Install::Other, |p| Install::Script(p.to_path_buf()))
    } else if (named(1, "release") || named(1, "debug")) && program.ancestors().any(|d| d.join("CACHEDIR.TAG").exists()) {
        Install::Source
    } else {
        Install::Other
    }
}

/// `v2026.12.26` as numbers, to compare. None for anything else, which keeps a
/// strange name out of addresses too.
fn numbers(version: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = version.strip_prefix('v').unwrap_or(version).split('.').map(|p| p.parse().ok()).collect();
    parts.filter(|p| p.len() == 3)
}

/// Whether release `a` is newer than `b`.
pub fn newer(a: &str, b: &str) -> bool {
    matches!((numbers(a), numbers(b)), (Some(a), Some(b)) if a > b)
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder().user_agent("llm-rs").connect_timeout(Duration::from_secs(10)).timeout(Duration::from_secs(60)).build()?)
}

/// The newest release's version, without the `v`.
pub async fn latest() -> Result<String> {
    // The page's address ends with the tag; unlike the API it has no low limit.
    let page = client()?.get(format!("{RELEASES}/latest")).send().await.context("cannot reach GitHub")?.error_for_status()?;
    let tag = page.url().path_segments().and_then(|mut s| s.next_back()).unwrap_or_default();
    ensure!(numbers(tag).is_some(), "GitHub names no latest release");
    Ok(tag.trim_start_matches('v').to_string())
}

/// What to do by hand where the program cannot replace itself.
fn by_hand(install: &Install, version: &str) -> String {
    let get = format!("{RELEASES}/download/v{version}");
    let arch = std::env::consts::ARCH;
    match install {
        Install::Source => "This copy was built from source: get the new source with `git pull` and build it again.".into(),
        Install::Package if cfg!(target_os = "macos") => format!("Open this package to update:\n  {get}/llm-rs-macos-{arch}.pkg"),
        Install::Package => {
            let file = format!("llm-rs-linux-{arch}");
            let (end, tool) = if Path::new("/usr/bin/pacman").exists() {
                ("pkg.tar.zst", "sudo pacman -U")
            } else if Path::new("/usr/bin/apt-get").exists() {
                ("deb", "sudo apt install")
            } else if Path::new("/usr/bin/zypper").exists() {
                ("rpm", "sudo zypper install --allow-unsigned-rpm")
            } else {
                ("rpm", "sudo dnf install")
            };
            format!("This copy came as a package. To update it:\n  curl -fLO {get}/{file}.{end}\n  {tool} ./{file}.{end}")
        }
        _ if cfg!(windows) => format!("Run the new installer; it replaces this version:\n  {get}/llm-rs-windows-x86_64-setup.exe"),
        _ if cfg!(feature = "vulkan") => "This copy was built with Vulkan, which the releases do not have yet: an update would take the GPU away.".into(),
        _ => format!("This copy was not put here by the installer. To install the new version:\n  curl -fsSL {get}/install.sh | sh"),
    }
}

async fn text(http: &reqwest::Client, url: &str) -> Result<String> {
    Ok(http.get(url).send().await.and_then(|r| r.error_for_status()).with_context(|| format!("cannot download {url}"))?.text().await?)
}

/// The SHA-256 of `file` in the text of a `SHA256SUMS`.
fn sum_of<'a>(sums: &'a str, file: &str) -> Option<&'a str> {
    sums.lines().filter_map(|l| l.split_once(char::is_whitespace)).find(|(_, f)| f.trim_start().trim_start_matches('*') == file).map(|(s, _)| s)
}

async fn run_installer(prefix: &Path, version: &str) -> Result<()> {
    let (http, get) = (client()?, format!("{RELEASES}/download/v{version}"));
    let script = text(&http, &format!("{get}/install.sh")).await?;
    let sums = text(&http, &format!("{get}/SHA256SUMS")).await?;
    let want = sum_of(&sums, "install.sh").context("the release has no checksum for its installer")?;
    ensure!(format!("{:x}", sha2::Sha256::digest(&script)) == want, "the installer's checksum is wrong: nothing was changed");
    let done = tokio::process::Command::new("sh")
        .args(["-c", &script])
        .env("LLM_PREFIX", prefix)
        .env("LLM_VERSION", format!("v{version}"))
        .env("LLM_VARIANT", if cfg!(feature = "cuda") { "cuda" } else { "cpu" })
        .env_remove("LLM_BASE_URL")
        .stdin(std::process::Stdio::null())
        .status()
        .await
        .context("cannot run sh")?;
    ensure!(done.success(), "the installer stopped; the old version is still in place unless it says otherwise");
    Ok(())
}

pub async fn execute(args: UpdateArgs) -> Result<()> {
    let version = match &args.to {
        Some(v) => {
            ensure!(numbers(v).is_some(), "{v} is not a version such as v2026.12.26");
            v.trim_start_matches('v').to_string()
        }
        None => {
            let found = latest().await?;
            if !newer(&found, CURRENT) {
                println!("llm-rs {CURRENT} is the newest version.");
                return Ok(());
            }
            println!("llm-rs {found} is out. This is {CURRENT}.");
            found
        }
    };
    if args.check {
        println!("Get it with: llm update");
        return Ok(());
    }
    let program = std::env::current_exe()?.canonicalize()?;
    match install_of(&program) {
        Install::Script(prefix) if !cfg!(windows) && !cfg!(feature = "vulkan") => run_installer(&prefix, &version).await?,
        other => bail!("{}", by_hand(&other, &version)),
    }
    println!("Updated to {version}. Programs still running, such as `llm ui`, use it once started again.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_as_numbers() {
        assert!(newer("2027.1.2", "2026.12.26"));
        assert!(newer("v2026.12.26", "2026.9.30"));
        assert!(!newer("2026.12.26", "2026.12.26"));
        assert!(!newer("2026.9.30", "2026.12.26"));
        assert!(!newer("latest", "2026.12.26"));
        assert_eq!(numbers("v1.2.3/../../x"), None);
        assert!(numbers(CURRENT).is_some());
    }

    #[test]
    #[cfg(unix)]
    fn finds_out_how_it_was_installed() {
        let of = |p: &str| install_of(Path::new(p));
        assert_eq!(of("/home/a/.local/lib/llm-rs/llm"), Install::Script("/home/a/.local".into()));
        assert_eq!(of("/usr/bin/llm"), Install::Package);
        assert_eq!(of("/usr/local/bin/llm"), Install::Package);
        assert_eq!(of("/home/a/Downloads/llm-rs-linux-x86_64/llm"), Install::Other);
        assert_eq!(of("/root/.local/share/llm-rs/bin/llm"), Install::Other);
    }

    #[test]
    fn a_checksum_belongs_to_its_file() {
        let sums = "aa  my-install.sh\nbb  install.sh\ncc *llm.zip\n";
        assert_eq!(sum_of(sums, "install.sh"), Some("bb"));
        assert_eq!(sum_of(sums, "llm.zip"), Some("cc"));
        assert_eq!(sum_of(sums, "llm"), None);
    }
}
