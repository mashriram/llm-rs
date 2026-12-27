//! A second, much smaller model that writes ahead of the one that answers
//! (speculative decoding with a draft model). It may be of any family and kept
//! in any format, as long as its tokens mean the same.

use std::collections::HashMap;

use anyhow::{ensure, Result};
use llm_core::backend::LlmBackend;
use llm_core::types::{BatchInput, BlockId, SeqId, TokenId};

use crate::block_allocator::BlockAllocator;

/// Tokens it reads at once while it catches up with a long prompt.
const CHUNK: usize = 1024;

pub struct Draft {
    backend: Box<dyn LlmBackend>,
    blocks: BlockAllocator,
    block_size: usize,
    /// By token id: whether both models mean the same by it.
    shared: Vec<bool>,
    /// The longest text it can follow.
    longest: usize,
    following: HashMap<SeqId, Follower>,
    /// Tokens per second when it reads a longer text.
    reads: Option<f64>,
}

#[derive(Default)]
struct Follower {
    /// Tokens whose KV it has.
    read: Vec<TokenId>,
    blocks: Vec<BlockId>,
}

/// What a sequence has said, and how many tokens to write after that.
pub struct Ask<'a> {
    pub seq_id: SeqId,
    pub said: &'a [TokenId],
    pub tokens: usize,
}

impl Draft {
    /// `shared[t]`: token `t` is the same for both models.
    pub fn new(backend: Box<dyn LlmBackend>, shared: Vec<bool>, blocks: usize, longest: usize) -> Result<Self> {
        ensure!(backend.supports_rewind(), "a model with recurrent state cannot write ahead: it cannot take tokens back");
        let block_size = backend.kv_cache_config().block_size;
        ensure!(block_size > 0, "the backend reported KV blocks of no size");
        Ok(Self { backend, blocks: BlockAllocator::new(blocks), block_size, shared, longest, following: HashMap::new(), reads: None })
    }

    /// How long it will likely take to read what it has not read of a text of
    /// `said` tokens. `rate`: how many the large model reads per second.
    pub fn reading(&self, seq_id: SeqId, said: usize, rate: Option<f64>) -> f64 {
        let unread = said.saturating_sub(self.following.get(&seq_id).map_or(0, |f| f.read.len()));
        match self.reads.or(rate) {
            Some(rate) if unread > crate::scheduler::MOST_GUESSES + 1 => unread as f64 / rate,
            _ => 0.0,
        }
    }

    /// What may follow each text; empty where it cannot tell. The flag says
    /// whether it only had to go on, without much to read first.
    pub fn write_ahead(&mut self, asks: &[Ask<'_>]) -> Result<(Vec<Vec<TokenId>>, bool)> {
        let mut written = vec![Vec::new(); asks.len()];
        let mut steady = true;
        let mut open = Vec::new();
        for (i, a) in asks.iter().enumerate() {
            if a.tokens > 0 && self.follow(a)? {
                open.push(i);
            }
        }
        let (started, mut unread_in_all) = (std::time::Instant::now(), 0);
        // First what each has not read yet, then its own tokens one by one.
        for round in 0.. {
            open.retain(|&i| asks[i].tokens > written[i].len());
            if open.is_empty() {
                break;
            }
            let mut feeds = Vec::with_capacity(open.len());
            for &i in &open {
                let a = &asks[i];
                let feed = if round == 0 {
                    let read = self.following.get(&a.seq_id).map_or(0, |f| f.read.len());
                    let mut unread = &a.said[read..];
                    unread_in_all += unread.len();
                    steady &= unread.len() <= crate::scheduler::MOST_GUESSES + 1;
                    while unread.len() > CHUNK {
                        let (now, later) = unread.split_at(CHUNK);
                        self.step(&[(a.seq_id, now.to_vec())])?;
                        unread = later;
                    }
                    unread.to_vec()
                } else {
                    written[i].last().map(|&t| vec![t]).unwrap_or_default()
                };
                feeds.push((a.seq_id, feed));
            }
            let next = self.step(&feeds)?;
            if unread_in_all >= 256 && round == 0 {
                let rate = unread_in_all as f64 / started.elapsed().as_secs_f64().max(1e-6);
                self.reads = Some(self.reads.map_or(rate, |r| 0.7 * r + 0.3 * rate));
            }
            let mut unknown = Vec::new();
            for (&i, t) in open.iter().zip(next) {
                if self.shared.get(t as usize) == Some(&true) {
                    written[i].push(t);
                } else {
                    unknown.push(i);
                }
            }
            open.retain(|i| !unknown.contains(i));
        }
        Ok((written, steady))
    }

    /// Goes back to where its text and `a`'s part, and makes room.
    /// `false`: it cannot follow this one.
    fn follow(&mut self, a: &Ask<'_>) -> Result<bool> {
        let len = a.said.len() + a.tokens;
        let before = self.following.get(&a.seq_id).map_or(&[][..], |f| &f.read);
        let common = before.iter().zip(a.said).take_while(|(x, y)| x == y).count().min(a.said.len().saturating_sub(1));
        let known = a.said[common..].iter().all(|&t| self.shared.get(t as usize) == Some(&true));
        let had = before.len();
        if !known || a.said.is_empty() || len > self.longest {
            self.forget(a.seq_id)?;
            return Ok(false);
        }
        if !self.following.contains_key(&a.seq_id) {
            self.backend.begin_sequence(a.seq_id, 0)?;
        } else if common < had {
            self.backend.rewind(a.seq_id, common)?;
        }
        let f = self.following.entry(a.seq_id).or_default();
        f.read.truncate(common);
        while f.blocks.len() < len.div_ceil(self.block_size) {
            if self.blocks.free_blocks() == 0 {
                self.forget(a.seq_id)?;
                return Ok(false);
            }
            f.blocks.push(self.blocks.allocate()?);
        }
        Ok(true)
    }

    /// Reads each text on and gives the likeliest token after it.
    fn step(&mut self, feeds: &[(SeqId, Vec<TokenId>)]) -> Result<Vec<TokenId>> {
        let n = feeds.len();
        let mut b = BatchInput {
            seq_ids: Vec::with_capacity(n),
            token_ids: Vec::new(),
            cu_seqlens: vec![0],
            block_tables: Vec::with_capacity(n),
            is_prefill: Vec::with_capacity(n),
            media: Vec::new(),
            need_logits: vec![false; n],
            sampling: Vec::new(),
            penalty_tokens: Vec::new(),
            adapters: Vec::new(),
            guesses: Vec::new(),
        };
        for (id, tokens) in feeds {
            b.seq_ids.push(*id);
            b.token_ids.extend_from_slice(tokens);
            b.cu_seqlens.push(b.token_ids.len() as u32);
            b.block_tables.push(self.following.get(id).map(|f| f.blocks.clone()).unwrap_or_default());
            b.is_prefill.push(tokens.len() > 1);
        }
        let out = self.backend.forward_pass(&b)?;
        ensure!(out.next_tokens.len() == n, "the backend returned {} tokens for {n} sequences", out.next_tokens.len());
        for (id, tokens) in feeds {
            if let Some(f) = self.following.get_mut(id) {
                f.read.extend_from_slice(tokens);
            }
        }
        Ok(out.next_tokens)
    }

    fn forget(&mut self, seq_id: SeqId) -> Result<()> {
        let Some(f) = self.following.remove(&seq_id) else { return Ok(()) };
        for &b in &f.blocks {
            self.blocks.free(b)?;
        }
        self.backend.release_blocks(&f.blocks);
        self.backend.clear_sequence(seq_id);
        Ok(())
    }

    /// Forgets every sequence for which `runs` is false.
    pub fn keep(&mut self, runs: impl Fn(SeqId) -> bool) -> Result<()> {
        let gone: Vec<SeqId> = self.following.keys().copied().filter(|&id| !runs(id)).collect();
        gone.into_iter().try_for_each(|id| self.forget(id))
    }

    pub fn blocks_used(&self) -> usize {
        self.blocks.capacity() - self.blocks.free_blocks()
    }
}
