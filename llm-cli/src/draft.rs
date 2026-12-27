//! `--draft`: which small model writes ahead of the one that answers.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use llm_core::tokenizer::LlmTokenizer;
use llm_scheduler::draft::Draft;
use tracing::{info, warn};

use crate::models::{self, Model};

/// A small model has to take this many times less room, or it is hardly faster.
const SMALLER: u64 = 3;
/// How many tokens both models must have in common.
const SHARED: f64 = 0.95;

/// Loads the model that `choice` names; `auto` looks for one among those on
/// this computer. `None`, with the reason in the log, where `auto` finds none.
/// `blocks`: KV blocks of the model that answers, `rewinds`: whether it can
/// check what another wrote.
pub fn load(choice: &str, target: &Path, tokenizer: &LlmTokenizer, rewinds: bool, blocks: usize, gpu: usize) -> Result<Option<Draft>> {
    if choice == "off" {
        return Ok(None);
    }
    let auto = choice == "auto";
    if !rewinds {
        let why = "this model keeps recurrent state, so it cannot check what a small model wrote ahead";
        anyhow::ensure!(auto, "--draft: {why}");
        warn!("--draft auto: none is used: {why}");
        return Ok(None);
    }
    if !auto {
        let path = PathBuf::from(models::resolve(choice)?);
        return open(&path, tokenizer, blocks, gpu).with_context(|| format!("--draft {choice}")).map(Some);
    }
    for m in candidates(target)? {
        match open(&m.path, tokenizer, blocks, gpu) {
            Ok(d) => {
                eprintln!("  [draft] {} writes ahead where that is faster", m.name);
                return Ok(Some(d));
            }
            Err(e) => info!("--draft auto: not {}: {e:#}", m.name),
        }
    }
    warn!("--draft auto: no model on this computer is much smaller and has the same tokens; `llm pull` a small one of the same family. Repeated text is still guessed");
    Ok(None)
}

/// Models that are much smaller than `target`, those of about an eighth first.
fn candidates(target: &Path) -> Result<Vec<Model>> {
    let mut dirs = models::folders(Vec::new())?;
    // Next to the model, or next to its folder.
    dirs.extend(target.ancestors().skip(1).take(2).filter(|d| !d.as_os_str().is_empty() && d.parent().is_some()).map(Path::to_path_buf));
    let mut all = models::list(&dirs);
    all.retain(|m| m.missing == 0 && m.bytes > 0);
    let real = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    let target = real(target);
    let size = all.iter().find(|m| real(&m.path) == target).map(|m| m.bytes);
    let size = size.with_context(|| format!("cannot tell the size of {}", target.display()))?;
    all.retain(|m| m.bytes.saturating_mul(SMALLER) <= size);
    let off = |m: &Model| ((m.bytes as f64 * 8.0 / size as f64).ln().abs() * 1e6) as u64;
    all.sort_by_key(|m| (off(m), real(&m.path)));
    all.dedup_by_key(|m| real(&m.path));
    Ok(all)
}

fn open(path: &Path, tokenizer: &LlmTokenizer, blocks: usize, gpu: usize) -> Result<Draft> {
    let own = LlmTokenizer::from_file(crate::resolve_tokenizer_path(path)?)?;
    let shared = tokenizer.shared_with(&own);
    let same = shared.iter().filter(|s| **s).count() as f64 / tokenizer.vocab_size().max(1) as f64;
    anyhow::ensure!(same >= SHARED, "only {:.0}% of the tokens are the same in both models", same * 100.0);
    let (backend, meta) = crate::load_candle_backend_on_device(path, false, false, None, gpu)?;
    let longest = if meta.max_seq_len == 0 { usize::MAX } else { meta.max_seq_len };
    Draft::new(backend, shared, blocks, longest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_much_smaller_models_are_looked_at() -> Result<()> {
        let d = std::env::temp_dir().join(format!("llm_draft_{}", std::process::id()));
        for (name, bytes) in [("big.gguf", 8000), ("half.gguf", 4000), ("eighth.gguf", 1000), ("tiny.gguf", 10), ("quarter.gguf", 2000)] {
            std::fs::create_dir_all(d.join("sub"))?;
            std::fs::write(d.join(name), vec![0u8; bytes])?;
        }
        let names: Vec<_> = candidates(&d.join("big.gguf"))?.into_iter().filter(|m| m.path.starts_with(&d)).map(|m| m.name).collect();
        std::fs::remove_dir_all(&d)?;
        let at = |n: &str| names.iter().position(|m| m.starts_with(n));
        assert_eq!((at("eighth"), at("quarter"), at("tiny"), at("half"), at("big")), (Some(0), Some(1), Some(2), None, None), "{names:?}");
        Ok(())
    }
}
