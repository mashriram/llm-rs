//! Requests that take turns for want of KV blocks, on every small reference
//! model: each gets the answer it gets with room for all. And the same answer
//! whether or not its tokens are guessed, or written ahead by a small model.

#[path = "../../llm-core/tests/common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, ensure, Result};
use common::reference::{self, Expected};
use llm_core::backend::LlmBackend;
use llm_core::types::{InferRequest, SampleParams};
use llm_scheduler::draft::Draft;
use llm_scheduler::scheduler::{Scheduler, StepOutcome};

/// The answers with `blocks` KV blocks, and how often a request was paused.
fn answers(dir: &Path, prompts: &[Vec<u32>], blocks: usize) -> Result<(BTreeMap<u64, Vec<u32>>, u64)> {
    let mut s = Scheduler::new(Box::new(reference::load(dir)?), blocks)?;
    s.set_guesses(0);
    let got = run(&mut s, prompts)?;
    Ok((got, s.paused_tasks().1))
}

fn run(s: &mut Scheduler, prompts: &[Vec<u32>]) -> Result<BTreeMap<u64, Vec<u32>>> {
    for (i, p) in prompts.iter().enumerate() {
        s.add_request(InferRequest {
            seq_id: i as u64,
            prompt_tokens: p.clone(),
            sample_params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 0, repetition_penalty: 1.0, max_new_tokens: NEW, ignore_eos: true },
            max_new_tokens: NEW,
            media: Default::default(),
            adapters: Default::default(),
            constraint: None,
        });
    }
    let mut got: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for _ in 0..1000 {
        if !s.has_work() {
            return Ok(got);
        }
        for o in s.step_events()? {
            match o {
                StepOutcome::Token { seq_id, token_id, .. } => got.entry(seq_id).or_default().push(token_id),
                StepOutcome::Error { seq_id, message } => bail!("request {seq_id}: {message}"),
            }
        }
    }
    bail!("the requests never end")
}

const NEW: usize = 30;

/// Whether one model gives the same answers every way.
fn family(name: &str, dir: &Path, guesses: &mut (u64, u64)) -> Result<bool> {
    let e: Expected = serde_json::from_slice(&std::fs::read(dir.join("expected.json"))?)?;
    let prompts: Vec<Vec<u32>> = [14, 21, 9].iter().enumerate().map(|(i, &n)| e.tokens.iter().cycle().skip(i).step_by(i + 1).take(n).copied().collect()).collect();
    let block = reference::load(dir)?.kv_cache_config().block_size;
    let longest = (21 + NEW).div_ceil(block) + 1;
    let (roomy, none) = answers(dir, &prompts, 64)?;
    let (tight, pauses) = answers(dir, &prompts, longest)?;
    println!("{name}: {pauses} pauses, same {}", roomy == tight);
    ensure!(none == 0 && pauses > 0, "{none} and {pauses} pauses");
    let mut s = Scheduler::new(Box::new(reference::load(dir)?), 64)?;
    s.guess_always();
    let guessed = run(&mut s, &prompts)?;
    let stats = s.guess_stats();
    println!("{name}: {} of {} guesses right, same {}", stats.1, stats.0, guessed == roomy);
    guesses.0 += stats.0;
    guesses.1 += stats.1;
    // The model writes ahead of itself, where it can take tokens back.
    let mut same = roomy == tight && guessed == roomy;
    if reference::load(dir)?.supports_rewind() {
        let mut s = Scheduler::new(Box::new(reference::load(dir)?), 64)?;
        s.guess_always();
        s.set_draft(Draft::new(Box::new(reference::load(dir)?), vec![true; 1 << 20], 64, usize::MAX)?)?;
        let ahead = run(&mut s, &prompts)?;
        let (n, right) = s.guess_stats();
        println!("{name}: {right} of {n} written ahead right, same {}", ahead == roomy);
        ensure!(s.steps_by_source()[2] > 0, "nothing was written ahead");
        same &= ahead == roomy;
    }
    Ok(same)
}

#[test]
fn every_family_answers_the_same_after_a_pause_and_when_guessed() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../llm-core/tests/reference");
    let mut wrong = Vec::new();
    let mut models = 0;
    let mut guesses = (0, 0);
    for dir in std::fs::read_dir(root)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("expected.json").is_file()) {
        let name = dir.file_name().unwrap_or_default().to_string_lossy().to_string();
        models += 1;
        match family(&name, &dir, &mut guesses) {
            Ok(true) => {}
            Ok(false) => wrong.push(name),
            Err(e) => {
                println!("{name}: {e:#}");
                wrong.push(name);
            }
        }
    }
    assert!(guesses.1 > 0 && guesses.1 < guesses.0, "{guesses:?} guesses and right ones");
    assert!(wrong.is_empty() && models > 20, "of {models} models, wrong: {wrong:?}");
    Ok(())
}
