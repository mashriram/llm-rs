//! Logits against the reference implementations.
//!
//! `tests/reference/*` are tiny random-weight models made with Hugging Face
//! transformers (and llama.cpp's converter for the `.gguf` ones) by
//! `scripts/gen_reference_models.py`; `expected.json` holds transformers' own
//! logits. `LLM_REFERENCE_DIR` checks another directory of such models.

mod common;
#[path = "common/tolerance.rs"]
mod tolerance;

use anyhow::{anyhow, bail, Context, Result};
use common::reference;
use llm_core::adapter::AdapterMix;
use llm_core::backend::LlmBackend;
use llm_core::types::BatchInput;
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
            Ok(d) if d <= tolerance::tolerance() => println!("ok   {name}: {d:.2e}"),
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

/// Two sequences of different lengths in one batch, prompt and next token,
/// get the logits that each gets alone.
#[test]
fn sequences_of_a_batch_do_not_mix() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference");
    for name in ["llama_linear", "mistral_window", "deepseek_v32_traced", "kimi_linear_traced", "minimax_traced", "rwkv_traced"] {
        let b = reference::load(&root.join(name))?;
        let tokens = reference::expected(&root.join(name))?.tokens;
        let block = b.kv_cache_config().block_size.max(1);
        let texts: [(&[u32], u32); 2] = [(&tokens[..19], 0), (&tokens[5..18], 100)];
        // Runs `n - 1` tokens of each text, then the last one.
        let run = |which: &[usize]| -> Result<Vec<Vec<f32>>> {
            let mut out = Vec::new();
            for last in [false, true] {
                let parts: Vec<&[u32]> = which.iter().map(|&i| texts[i].0).map(|t| if last { &t[t.len() - 1..] } else { &t[..t.len() - 1] }).collect();
                let batch = BatchInput {
                    seq_ids: which.iter().map(|&i| i as _).collect(),
                    token_ids: parts.concat(),
                    cu_seqlens: parts.iter().scan(0, |n, p| { *n += p.len() as u32; Some(*n) }).fold(vec![0], |mut v, n| { v.push(n); v }),
                    block_tables: which.iter().map(|&i| (0..texts[i].0.len().div_ceil(block) as u32).map(|x| x + texts[i].1).collect()).collect(),
                    is_prefill: vec![!last; which.len()],
                    media: vec![],
                    need_logits: vec![true; which.len()],
                    sampling: vec![],
                    penalty_tokens: vec![],
                    guesses: Vec::new(),
                    adapters: vec![],
                };
                out.extend(b.forward_pass(&batch)?.logits.context("no logits")?);
            }
            which.iter().for_each(|&i| b.clear_sequence(i as _));
            Ok(out)
        };
        let (both, one, two) = (run(&[0, 1])?, run(&[0])?, run(&[1])?);
        let alone = [&one[0], &two[0], &one[1], &two[1]];
        let far = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let mut worst = 0f32;
        for (x, y) in both.iter().zip(alone) {
            let d = far(x, y) / y.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            println!("{name}: {d:.2e}");
            worst = worst.max(d);
        }
        if !(worst <= tolerance::tolerance()) {
            bail!("{name}: {worst:.2e}");
        }
        // Different texts, or this shows nothing.
        assert!(far(&one[1], &two[1]) > 0.1, "{name}");
    }
    Ok(())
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
            if d > tolerance::tolerance() {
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
