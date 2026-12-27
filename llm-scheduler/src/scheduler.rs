use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use anyhow::{Result, anyhow, Context};
use tracing::error;
use llm_core::backend::LlmBackend;
use llm_core::types::*;
use crate::block_allocator::BlockAllocator;
use crate::draft::{Ask, Draft};
use crate::guess::{likely_left, Drafter, Guesser, Source, StepTimes, Way};
use crate::prefix_cache::{PrefixCache, Registered};

/// Typed per-sequence outcome from a single scheduler step.
#[derive(Debug, Clone)]
pub enum StepOutcome {
    Token {
        seq_id: SeqId,
        token_id: TokenId,
        is_eos: bool,
        finish_reason: Option<String>,
    },
    Error {
        seq_id: SeqId,
        message: String,
    },
}

/// Represents an active, running sequence in the scheduler.
#[derive(Debug, Clone)]
pub struct ActiveSequence {
    pub seq_id: SeqId,
    pub token_history: Vec<TokenId>,
    pub block_table: Vec<BlockId>,
    pub sample_params: SampleParams,
    pub max_new_tokens: usize,
    pub tokens_generated: usize,
    pub is_prefill: bool,
    /// Images/audio for the prompt; handed to the backend with the prompt
    /// only (decode never re-splices), and again after a pause.
    pub media: std::sync::Arc<MediaInputs>,
    /// Prompt tokens already prefilled (chunked prefill progress).
    pub prefill_pos: usize,
    /// Tokens whose KV is in this sequence's blocks.
    pub kv_len: usize,
    /// Prefix-cache registration progress; `None` when this sequence's
    /// blocks are not cached (media prompt, cache off, or its prefix was
    /// cached concurrently by another sequence).
    pub cache_chain: Option<CacheChain>,
    /// Fine-tuning adapters this sequence generates with.
    pub adapters: llm_core::adapter::AdapterMix,
    /// Leading tokens of `token_history` that are the prompt.
    pub prompt_len: usize,
    /// Its place in the order of admission. The latest is paused first.
    pub admitted: u64,
    /// What the answer has to look like, and how far it is.
    pub constraint: Option<Box<llm_core::constraint::Constraint>>,
    /// Whether guessing its next tokens pays off.
    pub guesser: Guesser,
    /// The same for a small model's guesses.
    pub drafter: Drafter,
}

impl ActiveSequence {
    /// Whether the next chunk is the prompt with its images and clips.
    fn splices_media(&self) -> bool {
        self.is_prefill && !self.media.is_empty() && self.prefill_pos < self.prompt_len
    }
}

/// The next token of an answer that has to follow a rule, and whether the
/// answer is complete with it.
fn draw_constrained(backend: &dyn LlmBackend, seq: &mut ActiveSequence, row: &mut [f32]) -> Result<(TokenId, bool)> {
    let constraint = seq.constraint.as_mut().context("no rule to follow")?;
    anyhow::ensure!(!row.is_empty(), "this backend returned no logits, which a constrained answer needs");
    constraint.mask(row)?;
    let token = backend.sample(row, &seq.sample_params, &seq.token_history)?;
    Ok((token, constraint.accept(token)?))
}

/// What became of the attempt to give a sequence KV blocks.
enum Placed {
    At { block_table: Vec<BlockId>, cached_tokens: usize, cache_chain: Option<CacheChain> },
    NoRoom,
    Refused(String),
}

/// Guesses for one step, one entry for each sequence in it.
struct Guessed {
    guesses: Vec<Vec<TokenId>>,
    /// What repeated text would have given where it was not used.
    unused: Vec<Vec<TokenId>>,
    source: Source,
    from_draft: Vec<bool>,
}

/// How far a sequence's full blocks have been offered to the prefix cache.
#[derive(Debug, Clone, Default)]
pub struct CacheChain {
    /// Last registered block (the next one's parent).
    pub parent: Option<BlockId>,
    /// Leading blocks already registered.
    pub registered: usize,
}

/// Fixed prefill tokens per step from `LLM_MAX_PREFILL_TOKENS`, if set.
fn prefill_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LLM_MAX_PREFILL_TOKENS").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0))
}

/// Prefill tokens to process in one step across all prefilling sequences.
/// Bigger chunks use a fast device better; smaller ones keep running
/// sequences from stalling. So the chunk is what the device was measured to
/// prefill in a bounded time, shorter while sequences are decoding.
fn prefill_budget(tokens_per_sec: Option<f64>, decoding: bool) -> usize {
    const MIN: usize = 512;
    const MAX: usize = 2048;
    let bound_secs = if decoding { 0.05 } else { 0.1 };
    tokens_per_sec.map_or(MIN, |r| ((r * bound_secs) as usize).clamp(MIN, MAX))
}

/// Tokens guessed at once, at most.
pub const MOST_GUESSES: usize = 16;

/// `LLM_GUESS_TOKENS`: the most tokens to guess at once, 0 for none.
fn guesses_wanted() -> usize {
    let asked = std::env::var("LLM_GUESS_TOKENS").ok().and_then(|v| v.parse().ok());
    asked.unwrap_or(MOST_GUESSES).min(MOST_GUESSES)
}

pub struct Scheduler {
    backend: Box<dyn LlmBackend>,
    block_allocator: BlockAllocator,
    waiting_queue: VecDeque<InferRequest>,
    running_queue: Vec<ActiveSequence>,
    /// Sequences whose blocks others needed, in the order of admission. They
    /// hold no KV and go on from their token history, before new requests.
    paused: VecDeque<ActiveSequence>,
    admitted: u64,
    pauses: u64,
    block_size: usize,
    /// Cached once at construction (doesn't change afterward) - avoids a
    /// `Vec<u32>` allocation/clone via `backend.eos_token_ids()` on every
    /// single decode step for every sequence.
    eos_token_ids: Vec<u32>,
    /// Outcomes for requests already removed from the waiting queue (admission
    /// rejections) whose step then failed. They are delivered by
    /// [`Self::take_undelivered`] or at the start of the next step, never dropped.
    undelivered: Vec<StepOutcome>,
    /// Measured prefill speed (tokens per second), see [`prefill_budget`].
    prefill_rate: Option<f64>,
    /// Block-level prefix cache; `None` when the backend can't start a
    /// sequence on shared blocks or `LLM_PREFIX_CACHE=0`.
    prefix_cache: Option<PrefixCache>,
    /// The most tokens to guess at once; 0 when the backend cannot take
    /// wrong ones back.
    most_guesses: usize,
    /// A small model that writes ahead.
    draft: Option<Draft>,
    step_times: StepTimes,
    guessed: u64,
    guessed_right: u64,
    /// Steps by the [`Source`] of their guesses.
    steps: [u64; 3],
    prompt_tokens_seen: u64,
    prompt_tokens_cached: u64,
}

/// Drops one reference per block; blocks that reach zero go back to the
/// pool and the backend drops their KV.
fn release_blocks(alloc: &mut BlockAllocator, backend: &dyn LlmBackend, blocks: &[BlockId]) -> Result<()> {
    let mut freed = Vec::new();
    for &b in blocks {
        if alloc.free(b)? {
            freed.push(b);
        }
    }
    if !freed.is_empty() {
        backend.release_blocks(&freed);
    }
    Ok(())
}

/// Evicts unused cached blocks until `n` blocks are free. `false` when that
/// is impossible right now (the rest are in use).
fn make_room(
    alloc: &mut BlockAllocator,
    cache: &mut Option<PrefixCache>,
    backend: &dyn LlmBackend,
    n: usize,
) -> Result<bool> {
    while alloc.free_blocks() < n {
        let Some(c) = cache.as_mut() else { return Ok(false) };
        let Some(b) = c.evict(|b| alloc.ref_count(b) == 1) else { return Ok(false) };
        release_blocks(alloc, backend, &[b])?;
    }
    Ok(true)
}

/// Offers `seq`'s newly completed full blocks to the cache (the cache takes
/// one reference on each block it keeps).
fn register_blocks(cache: &mut PrefixCache, alloc: &mut BlockAllocator, seq: &mut ActiveSequence, bs: usize) -> Result<()> {
    let Some(mut chain) = seq.cache_chain.take() else { return Ok(()) };
    while (chain.registered + 1) * bs <= seq.kv_len {
        let i = chain.registered;
        let Some(&block) = seq.block_table.get(i) else { break };
        match cache.register(chain.parent, &seq.adapters, &seq.token_history[i * bs..(i + 1) * bs], block) {
            Registered::Inserted => alloc.increment_ref(block)?,
            Registered::AlreadyCached => {}
            Registered::Duplicate => return Ok(()),
        }
        chain.parent = Some(block);
        chain.registered += 1;
    }
    seq.cache_chain = Some(chain);
    Ok(())
}

impl Scheduler {
    pub fn new(backend: Box<dyn LlmBackend>, block_pool_size: usize) -> Result<Self> {
        let kv_config = backend.kv_cache_config();
        let block_size = kv_config.block_size;

        // `block_size` comes straight from the backend's reported KV cache
        // config and is used as a division denominator below (needed_blocks
        // computation, capacity math). A backend that reports 0 would cause
        // a panic on every step(); fail loudly at construction time instead.
        if block_size == 0 {
            return Err(anyhow!(
                "Backend reported a KV cache block_size of 0, which is invalid \
                 (would cause a division by zero in the scheduler)"
            ));
        }

        let eos_token_ids = backend.eos_token_ids();
        let prefix_cache = if std::env::var("LLM_PREFIX_CACHE").as_deref() == Ok("0") {
            tracing::info!("prefix cache off (LLM_PREFIX_CACHE=0)");
            None
        } else if backend.supports_prefix_reuse() {
            Some(PrefixCache::new())
        } else {
            tracing::info!("prefix cache off: backend {} keeps per-sequence state outside KV blocks", backend.name());
            None
        };
        let most_guesses = if backend.supports_rewind() { guesses_wanted() } else { 0 };
        Ok(Self {
            most_guesses,
            draft: None,
            step_times: StepTimes::default(),
            guessed: 0,
            guessed_right: 0,
            steps: [0; 3],
            backend,
            block_allocator: BlockAllocator::new(block_pool_size),
            prefix_cache,
            prompt_tokens_seen: 0,
            prompt_tokens_cached: 0,
            waiting_queue: VecDeque::new(),
            running_queue: Vec::new(),
            paused: VecDeque::new(),
            admitted: 0,
            pauses: 0,
            block_size,
            eos_token_ids,
            undelivered: Vec::new(),
            prefill_rate: None,
        })
    }

    /// Guesses at most `n` tokens at once from now on (0: none), if the backend
    /// can take wrong ones back.
    pub fn set_guesses(&mut self, n: usize) {
        self.most_guesses = if self.backend.supports_rewind() { n.min(MOST_GUESSES) } else { 0 };
    }

    /// Steps without guesses, with guesses from repeats, and from a small model.
    pub fn steps_by_source(&self) -> [u64; 3] {
        self.steps
    }

    /// Lets a small model write ahead, whenever that is fastest.
    pub fn set_draft(&mut self, draft: Draft) -> Result<()> {
        anyhow::ensure!(self.backend.supports_rewind(), "this model keeps recurrent state, so it cannot check what a small model wrote ahead");
        self.draft = Some(draft);
        Ok(())
    }

    /// KV blocks of the small model in use, if there is one.
    pub fn draft_blocks_used(&self) -> Option<usize> {
        self.draft.as_ref().map(Draft::blocks_used)
    }

    /// Guesses whenever it can, also where that is slower. For tests: what they
    /// check must not depend on how fast the machine is.
    #[doc(hidden)]
    pub fn guess_always(&mut self) {
        self.step_times.ignored = true;
    }

    /// Tokens guessed so far, and how many of them the model said.
    pub fn guess_stats(&self) -> (u64, u64) {
        (self.guessed, self.guessed_right)
    }

    /// Add a new inference request to the scheduler's waiting queue.
    pub fn add_request(&mut self, request: InferRequest) {
        self.waiting_queue.push_back(request);
    }

    /// Execute a single serving engine step (legacy tuple API; delegates to `step_events`).
    pub fn step(&mut self) -> Result<Vec<(SeqId, TokenId, bool)>> {
        let events = self.step_events()?;
        Ok(events
            .into_iter()
            .map(|ev| match ev {
                StepOutcome::Token { seq_id, token_id, is_eos, .. } => (seq_id, token_id, is_eos),
                StepOutcome::Error { seq_id, .. } => (seq_id, 0, true),
            })
            .collect())
    }

    /// Execute a single serving engine step returning typed `StepOutcome` events
    /// so admission rejections, sampling failures, and KV-cache exhaustion are
    /// distinguished cleanly from normal EOS tokens.
    pub fn step_events(&mut self) -> Result<Vec<StepOutcome>> {
        let mut admission_results: Vec<StepOutcome> = std::mem::take(&mut self.undelivered);

        // Backend-reported capacity (recurrent state memory): admit no more
        // running sequences than it can hold; the rest wait in the queue.
        let max_running = self.backend.max_running_sequences().unwrap_or(usize::MAX);
        self.resume_paused(max_running, &mut admission_results)?;
        // Paused requests came first.
        while let Some(req) = self.waiting_queue.front().filter(|_| self.paused.is_empty()) {
            if self.running_queue.len() >= max_running {
                break;
            }
            let prompt_len = req.prompt_tokens.len();
            if prompt_len == 0 {
                let Some(req) = self.waiting_queue.pop_front() else { break };
                admission_results.push(StepOutcome::Error {
                    seq_id: req.seq_id,
                    message: "prompt must contain at least 1 token".to_string(),
                });
                continue;
            }
            let needed_blocks = (prompt_len + self.block_size - 1) / self.block_size;

            if needed_blocks > self.block_allocator.capacity() {
                let Some(req) = self.waiting_queue.pop_front() else { break };
                let msg = format!(
                    "prompt requires {} KV blocks ({} tokens) but pool capacity is only {} blocks",
                    needed_blocks, prompt_len, self.block_allocator.capacity()
                );
                error!("Rejecting request {}: {}", req.seq_id, msg);
                admission_results.push(StepOutcome::Error {
                    seq_id: req.seq_id,
                    message: msg,
                });
                continue;
            }

            if req.max_new_tokens == 0 {
                let Some(req) = self.waiting_queue.pop_front() else { break };
                // No token exists to report; a placeholder id would be decoded as text.
                admission_results.push(StepOutcome::Error {
                    seq_id: req.seq_id,
                    message: "max_new_tokens must be at least 1".to_string(),
                });
                continue;
            }

            // An adapter may have been unloaded since the request named it.
            // Refused here: in the forward pass it would fail the whole batch.
            if let Err(e) = self.backend.check_adapters(&req.adapters) {
                let seq_id = req.seq_id;
                self.waiting_queue.pop_front();
                admission_results.push(StepOutcome::Error { seq_id, message: format!("{e:#}") });
                continue;
            }

            let Some(req) = self.waiting_queue.pop_front() else { break };
            // One block for each running answer, or this one would soon be paused.
            let spare = self.running_queue.len();
            match self.place(req.seq_id, &req.prompt_tokens, req.media.is_empty(), &req.adapters, spare)? {
                // Not enough blocks *right now*; stop here to avoid thrashing.
                // Requests that can never fit were rejected above, so this
                // is retried once blocks free up.
                Placed::NoRoom => {
                    self.waiting_queue.push_front(req);
                    break;
                }
                Placed::Refused(message) => admission_results.push(StepOutcome::Error { seq_id: req.seq_id, message }),
                Placed::At { block_table, cached_tokens, cache_chain } => {
                    self.prompt_tokens_seen += prompt_len as u64;
                    self.prompt_tokens_cached += cached_tokens as u64;
                    self.admitted += 1;
                    self.running_queue.push(ActiveSequence {
                        seq_id: req.seq_id,
                        prompt_len,
                        admitted: self.admitted,
                        token_history: req.prompt_tokens,
                        block_table,
                        sample_params: req.sample_params,
                        max_new_tokens: req.max_new_tokens,
                        tokens_generated: 0,
                        is_prefill: true,
                        media: std::sync::Arc::new(req.media),
                        prefill_pos: cached_tokens,
                        kv_len: cached_tokens,
                        cache_chain,
                        adapters: req.adapters,
                        constraint: req.constraint,
                        guesser: Guesser::default(),
                        drafter: Drafter::default(),
                    });
                }
            }
        }

        if self.running_queue.is_empty() {
            return Ok(admission_results);
        }

        // 2. Construct BatchInput
        let mut seq_ids = Vec::new();
        let mut token_ids = Vec::new();
        let mut cu_seqlens = vec![0];
        let mut block_tables = Vec::new();
        let mut is_prefill = Vec::new();
        let mut media = Vec::new();
        let any_media = self.running_queue.iter().any(ActiveSequence::splices_media);
        let no_media = std::sync::Arc::new(MediaInputs::default());

        // Which sequences run this step, and how many tokens each.
        // (running_queue index, first token, token count, completes prompt)
        let decoding = self.running_queue.iter().any(|s| !s.is_prefill);
        let mut budget = prefill_override().unwrap_or_else(|| prefill_budget(self.prefill_rate, decoding));
        let mut parts: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(self.running_queue.len());
        for (qi, seq) in self.running_queue.iter().enumerate() {
            if !seq.is_prefill {
                parts.push((qi, seq.token_history.len() - 1, 1, true));
                continue;
            }
            let remaining = seq.token_history.len() - seq.prefill_pos;
            // Media placeholder runs must not be split across chunks.
            let take = if seq.splices_media() { seq.prompt_len - seq.prefill_pos } else { remaining.min(budget) };
            if take == 0 {
                continue;
            }
            budget = budget.saturating_sub(take);
            parts.push((qi, seq.prefill_pos, take, seq.prefill_pos + take == seq.token_history.len()));
        }

        let started = std::time::Instant::now();
        let Guessed { guesses, unused, source, from_draft } = self.guess(&parts);
        let writing = started.elapsed();

        let mut curr_offset = 0;
        for (&(qi, start, len, _), guess) in parts.iter().zip(&guesses) {
            let seq = &self.running_queue[qi];
            seq_ids.push(seq.seq_id);
            block_tables.push(seq.block_table.clone());
            is_prefill.push(seq.is_prefill);
            if any_media {
                media.push(if seq.splices_media() { seq.media.clone() } else { no_media.clone() });
            }
            token_ids.extend_from_slice(&seq.token_history[start..start + len]);
            token_ids.extend_from_slice(guess);
            curr_offset += (len + guess.len()) as u32;
            cu_seqlens.push(curr_offset);
        }
        let in_batch: Vec<&ActiveSequence> = parts.iter().map(|p| &self.running_queue[p.0]).collect();
        let chunk_state: HashMap<SeqId, (usize, bool)> =
            parts.iter().map(|&(qi, _, len, done)| (self.running_queue[qi].seq_id, (len, done))).collect();

        let batch_input = BatchInput {
            seq_ids,
            token_ids,
            cu_seqlens,
            block_tables,
            is_prefill,
            media,
            // Sequences are decided on the device: greedy -> argmax,
            // otherwise the backend's batched sampler. No logits cross over,
            // except where a constraint has to rule tokens out first.
            need_logits: parts.iter().map(|&(qi, _, _, done)| done && self.running_queue[qi].constraint.is_some()).collect(),
            sampling: in_batch.iter()
                .map(|s| (s.constraint.is_none() && !is_greedy(&s.sample_params)).then(|| s.sample_params.clone()))
                .collect(),
            penalty_tokens: in_batch.iter()
                .map(|s| {
                    let p = s.sample_params.repetition_penalty;
                    if s.constraint.is_none() && p > 0.0 && p != 1.0 { s.token_history.clone() } else { Vec::new() }
                })
                .collect(),
            adapters: if in_batch.iter().any(|s| !s.adapters.is_empty()) {
                in_batch.iter().map(|s| s.adapters.clone()).collect()
            } else {
                Vec::new()
            },
            guesses: if guesses.iter().any(|g| !g.is_empty()) { guesses.iter().map(Vec::len).collect() } else { Vec::new() },
        };

        // Nothing to run this step (e.g. every prefill chunk deferred).
        if batch_input.seq_ids.is_empty() {
            return Ok(admission_results);
        }

        // 3. Execute Forward Pass
        // Out of device memory: the failed step may already have advanced
        // in-place recurrent state for some layers, so it must NOT be retried
        // (that would apply those updates twice). Release rebuildable caches
        // (CUDA graphs, retired buffers) so later steps fit, and fail this
        // batch explicitly.
        let forward = std::time::Instant::now();
        let mut batch_output = match self.backend.forward_pass(&batch_input) {
            Ok(o) => o,
            Err(e) => {
                if format!("{e:?}").contains("OUT_OF_MEMORY") {
                    tracing::warn!("forward pass ran out of device memory; releasing cached device memory");
                    self.backend.release_cached_memory();
                }
                self.undelivered = admission_results;
                return Err(e).context("Backend forward pass failed in Scheduler");
            }
        };

        // Steps dominated by prefill tell how fast the device prefills. Media
        // steps also run an encoder, so they do not.
        let step_tokens = batch_input.token_ids.len();
        if step_tokens >= 256 && step_tokens >= 4 * batch_input.seq_ids.len() && !any_media {
            let rate = step_tokens as f64 / forward.elapsed().as_secs_f64().max(1e-6);
            self.prefill_rate = Some(self.prefill_rate.map_or(rate, |r| 0.7 * r + 0.3 * rate));
        }

        self.steps[source as usize] += 1;
        if batch_input.is_prefill.iter().all(|p| !p) {
            let guesses = batch_input.guesses.iter().sum();
            self.step_times.took(parts.len(), guesses, (started.elapsed() - writing).as_secs_f64());
        }

        // 4. Post-process and update sequence states
        let mut step_results = admission_results;
        let mut finished_seqs = Vec::new();

        // Index running_queue by seq_id once up front instead of doing an
        // O(n) linear `iter_mut().find()` scan per sequence per step (which
        // made this loop O(n^2) in the batch size).
        let mut index: HashMap<SeqId, usize> = HashMap::with_capacity(self.running_queue.len());
        for (idx, seq) in self.running_queue.iter().enumerate() {
            index.insert(seq.seq_id, idx);
        }

        // This step's tokens now have KV.
        for (seq_id, &(len, _)) in &chunk_state {
            let Some(&pos) = index.get(seq_id) else { continue };
            let seq = &mut self.running_queue[pos];
            seq.kv_len += len;
        }

        // Ruling tokens out takes a good part of a millisecond per answer:
        // all at once, on as many cores as there are.
        let mut waiting: HashMap<SeqId, &mut ActiveSequence> = self
            .running_queue
            .iter_mut()
            .filter(|s| s.constraint.is_some() && chunk_state.get(&s.seq_id).is_some_and(|c| c.1))
            .map(|s| (s.seq_id, s))
            .collect();
        let mut rows = std::mem::take(&mut batch_output.logits).unwrap_or_default();
        let outputs = batch_input.output_rows();
        anyhow::ensure!(
            batch_output.next_tokens.len() == outputs.len(),
            "the backend returned {} tokens for {} rows", batch_output.next_tokens.len(), outputs.len()
        );
        // Constrained sequences have a single row: they are not guessed.
        let constrained: Vec<_> = outputs.iter().zip(&mut rows).filter_map(|((i, _), row)| Some((waiting.remove(&batch_input.seq_ids[*i])?, row))).collect();
        let backend = self.backend.as_ref();
        let mut constrained: HashMap<SeqId, Result<(TokenId, bool)>> = constrained
            .into_par_iter()
            .map(|(seq, row)| (seq.seq_id, draw_constrained(backend, seq, row)))
            .collect();

        let mut first_row = 0;
        for (i, seq_id) in batch_input.seq_ids.iter().enumerate() {
            let guess = &guesses[i];
            let first = first_row;
            first_row += guess.len() + 1;
            // Find the active sequence in our running queue
            let Some(&pos) = index.get(seq_id) else { continue };
            let seq = &mut self.running_queue[pos];
            // Mid-prompt chunk: KV for these tokens is now cached; nothing
            // to sample until the prompt's last chunk has run.
            if let Some(&(len, done)) = chunk_state.get(seq_id) {
                if !done {
                    seq.prefill_pos += len;
                    continue;
                }
            }

            // Each row holds what the model says after the tokens before it, so
            // it counts only while the guesses before it were what it said.
            let mut right = 0;
            let mut sound = true;
            let mut ended = loop {
                // Sampling (or any other per-sequence post-processing) failing
                // for ONE sequence must never take down every other concurrent
                // request being served in this batch. Isolate the failure to
                // just this sequence: log it, send it a terminal event, abort
                // only it, and keep processing the rest of the batch normally.
                let at = first + right;
                let row = rows.get(at).filter(|r| !r.is_empty());
                let drawn = match (row, constrained.remove(seq_id)) {
                    (_, Some(drawn)) => drawn,
                    (Some(row), None) => self.backend.sample(row, &seq.sample_params, &seq.token_history).map(|token| (token, false)),
                    (None, None) if seq.constraint.is_some() => Err(anyhow::anyhow!("this backend returned no logits, which a constrained answer needs")),
                    (None, None) => Ok((batch_output.next_tokens[at], false)),
                };
                let (next_token, complete) = match drawn {
                    Ok(d) => d,
                    Err(e) => {
                        let msg = format!("Sampling failed for seq {}: {:#}", seq_id, e);
                        error!("{} (isolating failure to this sequence only)", msg);
                        step_results.push(StepOutcome::Error { seq_id: *seq_id, message: msg });
                        sound = false;
                        break true;
                    }
                };
                // Append next token to history
                seq.token_history.push(next_token);
                seq.tokens_generated += 1;

                let is_eos = complete || (!seq.sample_params.ignore_eos && self.eos_token_ids.contains(&next_token));
                let reached_max = seq.tokens_generated >= seq.max_new_tokens;
                let ends = is_eos || reached_max;
                step_results.push(StepOutcome::Token {
                    seq_id: *seq_id,
                    token_id: next_token,
                    is_eos: ends,
                    finish_reason: ends.then(|| if is_eos { "stop" } else { "length" }.to_string()),
                });
                seq.is_prefill &= ends;
                let hit = guess.get(right) == Some(&next_token);
                right += usize::from(hit);
                if ends || !hit {
                    break ends;
                }
            };
            self.guessed += guess.len() as u64;
            self.guessed_right += right as u64;
            if from_draft[i] {
                seq.drafter.learn(guess.len(), right);
            } else {
                seq.guesser.learn(guess.len(), right);
                seq.drafter.idle();
            }
            // What repeats would have said is free to check.
            if let Some(first) = unused[i].first() {
                seq.guesser.learn_unused(seq.token_history.get(seq.token_history.len() - right - 1) == Some(first));
            }
            seq.kv_len += right;
            // Tokens could be drawn, so the KV before them is sound: offer its
            // newly full blocks to other requests.
            if let Some(cache) = self.prefix_cache.as_mut().filter(|_| sound) {
                register_blocks(cache, &mut self.block_allocator, seq, self.block_size)?;
            }
            if !ended && right < guess.len() {
                if let Err(e) = self.backend.rewind(*seq_id, seq.kv_len) {
                    step_results.push(StepOutcome::Error { seq_id: *seq_id, message: format!("{e:#}") });
                    ended = true;
                }
            }
            if ended {
                finished_seqs.push(*seq_id);
            }
        }

        // 5. Clean up finished sequences and free their blocks
        if let Some(d) = self.draft.as_mut().filter(|_| !finished_seqs.is_empty()) {
            d.keep(|id| !finished_seqs.contains(&id))?;
        }
        for seq_id in finished_seqs {
            if let Some(pos) = self.running_queue.iter().position(|s| s.seq_id == seq_id) {
                let seq = self.running_queue.remove(pos);
                release_blocks(&mut self.block_allocator, self.backend.as_ref(), &seq.block_table)?;
                self.backend.clear_sequence(seq_id);
            }
        }
        self.grow_running(&mut step_results)?;

        Ok(step_results)
    }

    /// Guesses what each sequence of `parts` says next, from the source that
    /// is likely the fastest now.
    fn guess(&mut self, parts: &[(usize, usize, usize, bool)]) -> Guessed {
        let n = parts.len();
        let mut g = Guessed { guesses: vec![Vec::new(); n], unused: vec![Vec::new(); n], source: Source::None, from_draft: vec![false; n] };
        if self.most_guesses == 0 {
            return g;
        }
        // The most tokens a small model may write for each sequence, and how
        // many of the repeated ones are likely right.
        let (mut most_ahead, mut from_repeats) = (vec![0; n], vec![0.0; n]);
        for (i, &(qi, ..)) in parts.iter().enumerate() {
            let seq = &mut self.running_queue[qi];
            if seq.is_prefill || seq.constraint.is_some() {
                continue;
            }
            // As far as the sequence's blocks reach.
            let room = (seq.block_table.len() * self.block_size).saturating_sub(seq.token_history.len());
            let left = seq.max_new_tokens.saturating_sub(seq.tokens_generated + 1);
            let most = self.most_guesses.min(room).min(left);
            g.unused[i] = seq.guesser.guess(&seq.token_history, most).to_vec();
            from_repeats[i] = seq.guesser.expected(g.unused[i].len());
            // A small model does not see images.
            if self.draft.is_some() && seq.media.is_empty() {
                most_ahead[i] = most;
            }
        }
        let queue = &self.running_queue;
        // How many tokens it writes for sequence `i` if it goes on for
        // `rounds`: none where repeated text looks better.
        let ahead = |i: usize, rounds: usize| {
            let tokens = most_ahead[i].min(rounds);
            let right = queue[parts[i].0].drafter.expected(tokens);
            if right > from_repeats[i] { (tokens, right) } else { (0, from_repeats[i]) }
        };
        let mut ways = vec![Way {
            source: Source::Repeats,
            guesses: g.unused.iter().map(Vec::len).sum(),
            rounds: 0,
            right: from_repeats.iter().sum(),
            reading: 0.0,
        }];
        let reading: Vec<f64> = parts.iter().map(|p| {
            let s = &queue[p.0];
            let left = likely_left(s.tokens_generated, s.max_new_tokens.saturating_sub(s.tokens_generated)).max(1);
            self.draft.as_ref().map_or(0.0, |d| d.reading(s.seq_id, s.token_history.len(), self.prefill_rate)) / left as f64
        }).collect();
        for rounds in 1..=most_ahead.iter().copied().max().unwrap_or(0) {
            let mut way = Way { source: Source::Draft, guesses: 0, rounds, right: 0.0, reading: 0.0 };
            let mut asked = false;
            for i in 0..n {
                let (tokens, right) = ahead(i, rounds);
                if tokens > 0 {
                    asked = true;
                    // A step says this many of the tokens that are left.
                    way.reading += reading[i] * (1.0 + right);
                }
                way.guesses += if tokens > 0 { tokens } else { g.unused[i].len() };
                way.right += right;
            }
            if asked {
                ways.push(way);
            }
        }
        let Some(way) = self.step_times.best(n, &ways) else { return g };
        g.source = way.source;
        if let (Source::Draft, Some(d)) = (way.source, self.draft.as_mut()) {
            let asks: Vec<Ask<'_>> = parts.iter().enumerate()
                .map(|(i, p)| Ask { seq_id: queue[p.0].seq_id, said: &queue[p.0].token_history, tokens: ahead(i, way.rounds).0 })
                .collect();
            let started = std::time::Instant::now();
            match d.keep(|id| queue.iter().any(|s| s.seq_id == id)).and_then(|()| d.write_ahead(&asks)) {
                Ok((written, steady)) => {
                    if steady {
                        let rounds = written.iter().map(Vec::len).max().unwrap_or(0);
                        self.step_times.wrote(n, rounds, started.elapsed().as_secs_f64());
                    }
                    for (i, w) in written.into_iter().enumerate().filter(|(_, w)| !w.is_empty()) {
                        (g.guesses[i], g.from_draft[i]) = (w, true);
                    }
                }
                Err(e) => {
                    // Only speed is lost; its memory is free again.
                    error!("the small model that writes ahead failed and is not used any more: {e:#}");
                    self.draft = None;
                }
            }
        }
        for i in (0..n).filter(|&i| !g.from_draft[i]) {
            g.guesses[i] = std::mem::take(&mut g.unused[i]);
        }
        g
    }

    /// Finds KV blocks for `tokens`, of which the leading ones may be cached,
    /// and leaves `spare` blocks free besides.
    fn place(&mut self, seq_id: SeqId, tokens: &[TokenId], text_only: bool, adapters: &llm_core::adapter::AdapterMix, spare: usize) -> Result<Placed> {
        let needed = tokens.len().div_ceil(self.block_size);
        // Leading full blocks already cached for this prompt (a media
        // prompt's placeholder tokens don't identify its content).
        let mut block_table = match self.prefix_cache.as_mut() {
            Some(c) if text_only => c.lookup(tokens, self.block_size, adapters),
            _ => Vec::new(),
        };
        for &b in &block_table {
            self.block_allocator.increment_ref(b)?;
        }
        let hits = block_table.len();
        if !make_room(&mut self.block_allocator, &mut self.prefix_cache, self.backend.as_ref(), needed - hits + spare)? {
            release_blocks(&mut self.block_allocator, self.backend.as_ref(), &block_table)?;
            return Ok(Placed::NoRoom);
        }
        while block_table.len() < needed {
            block_table.push(self.block_allocator.allocate()?);
        }
        let cached_tokens = hits * self.block_size;
        if let Err(e) = self.backend.begin_sequence(seq_id, cached_tokens) {
            release_blocks(&mut self.block_allocator, self.backend.as_ref(), &block_table)?;
            return Ok(Placed::Refused(format!("{e:#}")));
        }
        let cache_chain = (self.prefix_cache.is_some() && text_only).then(|| CacheChain {
            parent: block_table[..hits].last().copied(),
            registered: hits,
        });
        Ok(Placed::At { block_table, cached_tokens, cache_chain })
    }

    /// Lets paused sequences go on, oldest first, once there is room for more
    /// than a few tokens: computing their history again has a price.
    fn resume_paused(&mut self, max_running: usize, results: &mut Vec<StepOutcome>) -> Result<()> {
        while self.running_queue.len() < max_running {
            let Some(mut seq) = self.paused.pop_front() else { break };
            let spare = match self.running_queue.len() {
                0 => 0,
                n => n + 1 + self.block_allocator.capacity() / 16,
            };
            match self.place(seq.seq_id, &seq.token_history, seq.media.is_empty(), &seq.adapters, spare)? {
                Placed::NoRoom => {
                    self.paused.push_front(seq);
                    break;
                }
                Placed::Refused(message) => results.push(StepOutcome::Error { seq_id: seq.seq_id, message }),
                Placed::At { block_table, cached_tokens, cache_chain } => {
                    tracing::debug!("sequence {} goes on, {cached_tokens} of {} tokens cached", seq.seq_id, seq.token_history.len());
                    (seq.block_table, seq.cache_chain) = (block_table, cache_chain);
                    (seq.is_prefill, seq.prefill_pos, seq.kv_len) = (true, cached_tokens, cached_tokens);
                    self.running_queue.push(seq);
                }
            }
        }
        Ok(())
    }

    /// Gives every sequence that filled its blocks another one, oldest first.
    /// When there is none, the latest sequence is paused. One that has all
    /// blocks to itself and needs more ends here.
    fn grow_running(&mut self, results: &mut [StepOutcome]) -> Result<()> {
        let mut full: Vec<(u64, SeqId)> = self
            .running_queue
            .iter()
            .filter(|s| !s.is_prefill && s.token_history.len() >= s.block_table.len() * self.block_size)
            .map(|s| (s.admitted, s.seq_id))
            .collect();
        full.sort_unstable();
        for (_, seq_id) in full {
            // It may have been paused for one before it.
            while let Some(at) = self.running_queue.iter().position(|s| s.seq_id == seq_id) {
                if make_room(&mut self.block_allocator, &mut self.prefix_cache, self.backend.as_ref(), 1)? {
                    let block = self.block_allocator.allocate()?;
                    self.running_queue[at].block_table.push(block);
                    break;
                }
                let alone = self.running_queue.len() == 1;
                let Some(latest) = (0..self.running_queue.len()).max_by_key(|&i| self.running_queue[i].admitted) else { break };
                let seq = self.running_queue.remove(latest);
                release_blocks(&mut self.block_allocator, self.backend.as_ref(), &seq.block_table)?;
                self.backend.clear_sequence(seq.seq_id);
                if alone {
                    tracing::warn!("sequence {seq_id} ends after {} tokens: it fills all {} KV blocks", seq.tokens_generated, self.block_allocator.capacity());
                    // Only its last token ends it.
                    let last = results.iter_mut().rev().find_map(|r| match r {
                        StepOutcome::Token { seq_id: id, is_eos, finish_reason, .. } if *id == seq_id => Some((is_eos, finish_reason)),
                        _ => None,
                    });
                    if let Some((is_eos, finish_reason)) = last {
                        (*is_eos, *finish_reason) = (true, Some("length".to_string()));
                    }
                } else {
                    self.pause(seq);
                }
            }
        }
        Ok(())
    }

    fn pause(&mut self, mut seq: ActiveSequence) {
        tracing::debug!("sequence {} pauses after {} tokens: all KV blocks are in use", seq.seq_id, seq.tokens_generated);
        seq.block_table.clear();
        seq.cache_chain = None;
        self.pauses += 1;
        let at = self.paused.partition_point(|p| p.admitted < seq.admitted);
        self.paused.insert(at, seq);
    }

    /// Loads (`Some(path)`) or unloads (`None`) adapter `id` on the backend.
    /// Unloading is refused while a queued or running request uses it.
    pub fn adapter_command(&mut self, id: llm_core::adapter::AdapterId, path: Option<&std::path::Path>) -> Result<()> {
        match path {
            Some(p) => self.backend.load_adapter(id, p),
            None => {
                let busy = self.running_queue.iter().chain(&self.paused).filter(|s| s.adapters.uses(id)).count()
                    + self.waiting_queue.iter().filter(|r| r.adapters.uses(id)).count();
                if busy > 0 {
                    return Err(anyhow!("adapter is in use by {busy} request(s)"));
                }
                self.backend.unload_adapter(id);
                Ok(())
            }
        }
    }

    /// See [`LlmBackend::check_adapters`].
    pub fn check_adapters(&self, mix: &llm_core::adapter::AdapterMix) -> Result<()> {
        self.backend.check_adapters(mix)
    }

    /// Cancel a single waiting, paused or running sequence, immediately freeing its KV
    /// blocks and backend-side sequence state (e.g. when an HTTP client disconnects).
    pub fn cancel_sequence(&mut self, seq_id: SeqId) {
        self.waiting_queue.retain(|r| r.seq_id != seq_id);
        self.paused.retain(|s| s.seq_id != seq_id);
        if let Some(d) = self.draft.as_mut() {
            let _ = d.keep(|id| id != seq_id);
        }
        if let Some(pos) = self.running_queue.iter().position(|s| s.seq_id == seq_id) {
            let seq = self.running_queue.remove(pos);
            let _ = release_blocks(&mut self.block_allocator, self.backend.as_ref(), &seq.block_table);
            self.backend.clear_sequence(seq_id);
        }
    }

    /// Why the backend can never answer again, if so.
    pub fn backend_failure(&self) -> Option<String> {
        self.backend.failure()
    }

    /// Abort all currently running sequences, freeing their allocated blocks.
    pub fn abort_all_running(&mut self) {
        if let Some(d) = self.draft.as_mut() {
            let _ = d.keep(|_| false);
        }
        for seq in std::mem::take(&mut self.running_queue) {
            let _ = release_blocks(&mut self.block_allocator, self.backend.as_ref(), &seq.block_table);
            // Same cleanup as the normal per-sequence-completion path (above):
            // without this, the backend's own per-sequence state (GPU KV-cache
            // blocks, KV-history cache, and any recurrent/matrix-memory state a
            // future architecture adds) never gets freed for an aborted
            // sequence - a real, confirmed bug found via this project's own
            // concurrency benchmarking: a single real OOM at one concurrency
            // level left enough backend-side state behind to make every
            // subsequent (even much smaller) concurrency level unusable in the
            // same long-lived engine, cascading one real failure into a
            // seemingly-permanent one.
            self.backend.clear_sequence(seq.seq_id);
        }
    }

    /// Admission outcomes held back by a failed step (see `undelivered`).
    pub fn take_undelivered(&mut self) -> Vec<StepOutcome> {
        std::mem::take(&mut self.undelivered)
    }

    pub fn running_sequence_ids(&self) -> Vec<SeqId> {
        self.running_queue.iter().map(|s| s.seq_id).collect()
    }

    pub fn running_tasks(&self) -> usize {
        self.running_queue.len()
    }

    pub fn waiting_tasks(&self) -> usize {
        self.waiting_queue.len()
    }

    /// Requests that hold no KV blocks for now, and how often that happened.
    pub fn paused_tasks(&self) -> (usize, u64) {
        (self.paused.len(), self.pauses)
    }

    /// Whether a step would have anything to do.
    pub fn has_work(&self) -> bool {
        !(self.running_queue.is_empty() && self.paused.is_empty() && self.waiting_queue.is_empty())
    }

    pub fn kv_blocks_capacity(&self) -> usize {
        self.block_allocator.capacity()
    }

    /// `(prompt tokens admitted, of which served from the prefix cache,
    /// blocks currently cached)`.
    pub fn device_memory(&self) -> Option<(u64, u64)> {
        self.backend.device_memory()
    }

    pub fn prefix_cache_stats(&self) -> (u64, u64, usize) {
        (self.prompt_tokens_seen, self.prompt_tokens_cached, self.prefix_cache.as_ref().map_or(0, PrefixCache::len))
    }

    pub fn kv_blocks_used(&self) -> usize {
        self.block_allocator
            .capacity()
            .saturating_sub(self.block_allocator.free_blocks())
    }
}

/// Greedy decoding: the backend's device-side argmax is the exact answer, so
/// the full logits row never has to leave the device.
fn is_greedy(p: &SampleParams) -> bool {
    p.temperature <= 1e-5 && (p.repetition_penalty - 1.0).abs() < 1e-6
}

#[cfg(test)]
mod prefill_budget_tests {
    use super::prefill_budget;

    #[test]
    fn chunk_follows_device_speed_and_running_streams() {
        assert_eq!(prefill_budget(None, false), 512);
        assert_eq!(prefill_budget(Some(300.0), true), 512); // slow CPU
        assert_eq!(prefill_budget(Some(22_000.0), true), 1100);
        assert_eq!(prefill_budget(Some(22_000.0), false), 2048);
    }
}
