//! Logits against the reference implementations.
//!
//! `tests/reference/*` are tiny random-weight models made with Hugging Face
//! transformers (and llama.cpp's converter for the `.gguf` ones) by
//! `scripts/gen_reference_models.py`; `expected.json` holds transformers' own
//! logits. `LLM_REFERENCE_DIR` checks another directory of such models.

mod common;

use anyhow::{anyhow, bail, Context, Result};
use common::reference;
use llm_core::adapter::AdapterMix;
use llm_core::backend::LlmBackend;
use std::path::{Path, PathBuf};

fn dirs(root: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(root)
        .with_context(|| root.display().to_string())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("expected.json").is_file())
        .collect();
    v.sort();
    Ok(v)
}

#[test]
fn logits_match_the_reference_models() -> Result<()> {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference");
    let given = std::env::var_os("LLM_REFERENCE_DIR").map(PathBuf::from);
    let root = given.as_ref().unwrap_or(&own);
    let models = dirs(root)?;
    if models.is_empty() {
        bail!("no reference models in {}", root.display());
    }
    let mut failed = Vec::new();
    for dir in &models {
        let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match reference::worst_difference(dir) {
            Ok(d) if d <= reference::tolerance() => println!("ok   {name}: {d:.2e}"),
            Ok(d) => {
                println!("DIFF {name}: {d:.2e}");
                failed.push(name);
            }
            Err(e) => {
                println!("ERR  {name}: {}", format!("{e:#}").replace('\n', " "));
                failed.push(name);
            }
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(anyhow!("{} of {} reference models differ: {failed:?}", failed.len(), models.len()))
    }
}

/// Every PEFT method, and a llama.cpp LoRA file, gives transformers' logits on
/// the Hugging Face model and on its GGUF file, whose Q and K rows are in
/// another order.
#[test]
fn adapters_fit_both_row_orders() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference/adapters");
    let mut wrong = Vec::new();
    for base in ["hf", "gguf"] {
        let b = reference::load(&root.join(base))?;
        let files = [("lora.gguf", "lora")].into_iter();
        let kinds = ["lora", "dora", "vera", "loha", "lokr", "ia3", "saved"].map(|k| (k, k));
        for (i, (adapter, kind)) in kinds.into_iter().chain(files).enumerate() {
            let id = i as u32 + 1;
            b.load_adapter(id, &root.join(adapter)).with_context(|| format!("{adapter} on {base}"))?;
            let want = serde_json::from_str(&std::fs::read_to_string(root.join(format!("{kind}.json")))?)?;
            let d = reference::difference(&b, &want, &AdapterMix::one(id))?;
            println!("{adapter} on {base}: {d:.2e}");
            if d > reference::tolerance() {
                wrong.push(format!("{adapter} on {base}: {d:.2e}"));
            }
        }
    }
    if wrong.is_empty() { Ok(()) } else { Err(anyhow!("{wrong:?}")) }
}

/// Rounding in BF16 could hide a small mistake: the same checks with every
/// number in F32, in a process of its own because the choice is made by
/// environment variables.
#[cfg(any(feature = "cuda", feature = "metal"))]
#[test]
fn an_accelerator_in_full_precision_matches_as_closely_as_the_cpu() -> Result<()> {
    let out = std::process::Command::new(std::env::current_exe()?)
        .args(["--nocapture", "--test-threads=1", "logits_match_the_reference_models", "adapters_fit_both_row_orders"])
        .envs([("LLM_ACT_DTYPE", "f32"), ("LLM_MATMUL_DTYPE", "f32")])
        .output()?;
    let text = String::from_utf8_lossy(&out.stdout);
    println!("{text}");
    if out.status.success() && text.contains("2 passed") {
        Ok(())
    } else {
        Err(anyhow!("{}", String::from_utf8_lossy(&out.stderr)))
    }
}
