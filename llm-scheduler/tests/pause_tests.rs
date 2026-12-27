//! Requests that together need more KV blocks than there are: they take turns
//! and each gets the answer it gets alone.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use anyhow::{anyhow, bail, ensure, Result};
use llm_core::backend::LlmBackend;
use llm_core::constraint::{Grammars, Rule};
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::*;
use llm_scheduler::draft::Draft;
use llm_scheduler::scheduler::{Scheduler, StepOutcome};

const BLOCK: usize = 4;

/// Its next token depends on every token of the sequence, read back from the
/// blocks they were stored in. So a lost, stale or shared block shows.
struct Remembers {
    reuse: bool,
    /// Repeats itself every five tokens, but for a surprise now and then.
    repeats: bool,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    blocks: HashMap<BlockId, [Option<TokenId>; BLOCK]>,
    lengths: HashMap<SeqId, usize>,
}

impl LlmBackend for Remembers {
    fn load_weights(&mut self, _: &std::path::Path) -> Result<ModelMeta> {
        bail!("not used")
    }
    fn forward_pass(&self, input: &BatchInput) -> Result<BatchOutput> {
        let mut s = self.state.lock().map_err(|_| anyhow!("poisoned"))?;
        let (mut next_tokens, mut rows) = (Vec::new(), Vec::new());
        for (i, id) in input.seq_ids.iter().enumerate() {
            let tokens = &input.token_ids[input.cu_seqlens[i] as usize..input.cu_seqlens[i + 1] as usize];
            let table = &input.block_tables[i];
            let start = s.lengths.get(id).copied().unwrap_or(0);
            if input.media.get(i).is_some_and(|m| !m.is_empty()) {
                ensure!(start == 0 && tokens.len() == 6 && tokens[0] == 7, "media came with {tokens:?} at {start}");
            }
            for (k, &t) in tokens.iter().enumerate() {
                let at = start + k;
                let block = *table.get(at / BLOCK).ok_or_else(|| anyhow!("{id}: no block for token {at}"))?;
                s.blocks.entry(block).or_default()[at % BLOCK] = Some(t);
            }
            let len = start + tokens.len();
            s.lengths.insert(*id, len);
            let first = len - input.guesses.get(i).copied().unwrap_or(0);
            let mut sum = 17u32;
            for at in 0..len {
                let t = s.blocks.get(&table[at / BLOCK]).and_then(|b| b[at % BLOCK]).ok_or_else(|| anyhow!("{id}: token {at} is not in its block"))?;
                sum = sum.wrapping_mul(31).wrapping_add(t);
                if at + 1 < first {
                    continue;
                }
                next_tokens.push(if self.repeats && at % 17 != 0 { 200 + (at % 5) as u32 } else { 100 + sum % 1000 });
                // A liking for each token that depends on all before it, too.
                let row = |t: u32| (sum.wrapping_mul(2 * t + 1) % 1009) as f32;
                rows.push(if input.need_logits[i] { (0..40).map(row).collect() } else { Vec::new() });
            }
        }
        Ok(BatchOutput { seq_ids: input.seq_ids.clone(), next_tokens, logits: Some(rows) })
    }
    fn sample(&self, row: &[f32], params: &SampleParams, history: &[TokenId]) -> Result<TokenId> {
        llm_core::sampler::sample_logits(row, params, history)
    }
    fn kv_cache_config(&self) -> KvCacheConfig {
        KvCacheConfig { n_layers: 1, n_kv_heads: 1, head_dim: 8, block_size: BLOCK, dtype: KvDtype::F16 }
    }
    fn name(&self) -> &str {
        "remembers"
    }
    fn supports_prefix_reuse(&self) -> bool {
        self.reuse
    }
    fn supports_rewind(&self) -> bool {
        true
    }
    fn rewind(&self, id: SeqId, tokens: usize) -> Result<()> {
        let mut s = self.state.lock().map_err(|_| anyhow!("poisoned"))?;
        let had = s.lengths.insert(id, tokens);
        ensure!(had.is_some_and(|h| h > tokens), "{id} went from {had:?} to {tokens}");
        Ok(())
    }
    fn begin_sequence(&self, id: SeqId, cached: usize) -> Result<()> {
        self.state.lock().map_err(|_| anyhow!("poisoned"))?.lengths.insert(id, cached);
        Ok(())
    }
    fn clear_sequence(&self, id: SeqId) {
        self.state.lock().unwrap().lengths.remove(&id);
    }
    fn release_blocks(&self, blocks: &[BlockId]) {
        let mut s = self.state.lock().unwrap();
        for b in blocks {
            s.blocks.remove(b);
        }
    }
}

fn request(seq_id: SeqId, prompt_tokens: Vec<TokenId>, max_new_tokens: usize) -> InferRequest {
    let sample_params = SampleParams { temperature: 0.0, top_p: 1.0, top_k: 0, repetition_penalty: 1.0, max_new_tokens, ignore_eos: true };
    InferRequest { seq_id, prompt_tokens, sample_params, max_new_tokens, media: Default::default(), adapters: Default::default(), constraint: None }
}

type Answers = BTreeMap<SeqId, (Vec<TokenId>, String)>;

/// All answers, and how often a request was paused.
fn answers(requests: &[InferRequest], reuse: bool, blocks: usize) -> Result<(Answers, u64)> {
    let mut s = Scheduler::new(Box::new(Remembers { reuse, repeats: false, state: Default::default() }), blocks)?;
    let got = run(&mut s, requests)?;
    Ok((got, s.paused_tasks().1))
}

fn run(s: &mut Scheduler, requests: &[InferRequest]) -> Result<Answers> {
    requests.iter().for_each(|r| s.add_request(r.clone()));
    let mut got = Answers::new();
    for _ in 0..5000 {
        if !s.has_work() {
            ensure!(s.kv_blocks_used() == s.prefix_cache_stats().2, "blocks were lost");
            return Ok(got);
        }
        for o in s.step_events()? {
            match o {
                StepOutcome::Token { seq_id, token_id, is_eos, finish_reason } => {
                    let (tokens, end) = got.entry(seq_id).or_default();
                    ensure!(end.is_empty(), "{seq_id} went on after its end");
                    tokens.push(token_id);
                    if is_eos {
                        *end = finish_reason.unwrap_or_default();
                    }
                }
                StepOutcome::Error { seq_id, message } => bail!("{seq_id}: {message}"),
            }
        }
    }
    bail!("the requests never end")
}

#[test]
fn requests_that_take_turns_answer_as_they_do_alone() -> Result<()> {
    let mut requests: Vec<_> = (0..7u32).map(|i| request(i.into(), (0..3 + 2 * i).map(|t| if t < 8 { t } else { t * i }).collect(), 20 + 3 * i as usize)).collect();
    let mut image = request(50, vec![7, 9, 9, 9, 9, 1], 30);
    image.media.images.push(MediaSource::Bytes(vec![1u8].into()));
    requests.insert(3, image);
    for reuse in [false, true] {
        let mut alone = Answers::new();
        for r in &requests {
            alone.extend(answers(std::slice::from_ref(r), reuse, 1000)?.0);
        }
        // The longest needs 14 blocks; all together about 70.
        for blocks in [14, 15, 17, 20, 31, 50, 100] {
            let (got, pauses) = answers(&requests, reuse, blocks)?;
            assert_eq!(got, alone, "{blocks} blocks, prefix cache {reuse}");
            assert!((pauses > 0) == (blocks < 50) || blocks == 50, "{pauses} pauses with {blocks} blocks");
            assert!(pauses < 200, "{pauses} pauses with {blocks} blocks");
        }
    }
    Ok(())
}

#[test]
fn guesses_never_change_an_answer() -> Result<()> {
    let requests: Vec<_> = (0..6u32).map(|i| request(i.into(), (0..3 + 4 * i).collect(), 60 + 7 * i as usize)).collect();
    for reuse in [false, true] {
        for blocks in [31, 60, 500] {
            let with = |guesses| -> Result<_> {
                let mut s = Scheduler::new(Box::new(Remembers { reuse, repeats: true, state: Default::default() }), blocks)?;
                s.set_guesses(guesses);
                s.guess_always();
                let got = run(&mut s, &requests)?;
                Ok((got, s.guess_stats(), s.paused_tasks().1))
            };
            let (plain, none, _) = with(0)?;
            assert_eq!(none, (0, 0));
            for guesses in [1, 3, 16] {
                let (got, (guessed, right), pauses) = with(guesses)?;
                assert_eq!(got, plain, "{guesses} guesses, {blocks} blocks, prefix cache {reuse}");
                assert!(right > 100 && right < guessed, "{right} of {guessed} guesses right");
                assert!(blocks > 31 || pauses > 0, "no pauses");
            }
        }
    }
    Ok(())
}

#[test]
fn a_small_model_never_changes_an_answer() -> Result<()> {
    let requests: Vec<_> = (0..6u32).map(|i| request(i.into(), (0..3 + 4 * i).collect(), 60 + 7 * i as usize)).collect();
    let remembers = |repeats| Box::new(Remembers { reuse: true, repeats, state: Default::default() });
    // One that is always right, one that never is, with room for all and for few.
    for (twin, draft_blocks, blocks) in [(true, 500, 500), (true, 40, 31), (false, 500, 60)] {
        let mut plain = Scheduler::new(remembers(true), blocks)?;
        plain.set_guesses(0);
        let want = run(&mut plain, &requests)?;
        let mut s = Scheduler::new(remembers(true), blocks)?;
        // It knows all tokens but one.
        let shared = (0..1200).map(|t| t != 203).collect();
        s.guess_always();
        s.set_draft(Draft::new(remembers(twin), shared, draft_blocks, 100)?)?;
        assert_eq!(run(&mut s, &requests)?, want, "{twin} {draft_blocks} {blocks}");
        assert!(s.steps_by_source()[2] > 0, "{:?}", s.steps_by_source());
        assert_eq!(s.draft_blocks_used(), Some(0), "blocks of the small model were lost");
    }
    Ok(())
}

/// The letters `a` to `z` and `,` as the tokens 0 to 26.
fn letters() -> Result<LlmTokenizer> {
    let vocab: Vec<String> = ('a'..='z').chain([',']).enumerate().map(|(i, c)| format!("\"{c}\":{i}")).collect();
    LlmTokenizer::from_str(&format!(
        r#"{{"version":"1.0","added_tokens":[],"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","merges":[],"vocab":{{{}}}}}}}"#,
        vocab.join(",")
    ))
}

#[test]
fn a_pause_does_not_loosen_what_an_answer_has_to_look_like() -> Result<()> {
    let rule = Grammars::new(&letters()?, &[])?.constraint(&Rule::Regex("([a-f]{3},){7}[x-z]".into()), &Default::default())?;
    let requests: Vec<_> = (0..6u32)
        .map(|i| {
            let mut r = request(i.into(), vec![i, 1, 2], 40);
            r.constraint = (i % 3 != 0).then(|| Box::new(rule.clone()));
            r
        })
        .collect();
    let (alone, none) = answers(&requests, true, 1000)?;
    let (tight, pauses) = answers(&requests, true, 20)?;
    assert!(none == 0 && pauses > 0, "{pauses} pauses");
    assert_eq!(tight, alone);
    for (id, (tokens, end)) in &tight {
        if id % 3 != 0 {
            assert_eq!((tokens.len(), end.as_str()), (29, "stop"));
            assert!(tokens.iter().enumerate().all(|(i, t)| if i == 28 { (23..26).contains(t) } else if i % 4 == 3 { *t == 26 } else { *t < 6 }), "{tokens:?}");
        } else {
            assert_eq!((tokens.len(), end.as_str()), (40, "length"));
        }
    }
    Ok(())
}

#[test]
fn only_an_answer_that_fills_everything_ends_early() -> Result<()> {
    // 5 blocks: 20 tokens. The first needs 43, the second 13.
    let (got, _) = answers(&[request(1, vec![1, 2, 3], 40), request(2, vec![4, 5, 6], 10)], false, 5)?;
    assert_eq!((got[&1].0.len(), got[&1].1.as_str()), (17, "length"));
    assert_eq!((got[&2].0.len(), got[&2].1.as_str()), (10, "length"));
    Ok(())
}

#[test]
fn a_paused_request_can_be_cancelled() -> Result<()> {
    let mut s = Scheduler::new(Box::new(Remembers { reuse: false, repeats: false, state: Default::default() }), 6)?;
    s.add_request(request(1, vec![1; 6], 14));
    s.add_request(request(2, vec![2; 6], 14));
    for _ in 0..200 {
        if s.paused_tasks().0 > 0 {
            break;
        }
        s.step_events()?;
    }
    // The one that came last.
    assert_eq!((s.paused_tasks(), s.running_sequence_ids()), ((1, 1), vec![1]));
    s.cancel_sequence(2);
    assert_eq!(s.paused_tasks().0, 0);
    while s.has_work() {
        s.step_events()?;
    }
    assert_eq!(s.kv_blocks_used(), 0);
    Ok(())
}
