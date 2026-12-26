//! Block-level prefix cache: full KV blocks keyed by their exact token
//! prefix, shared by later sequences that start with the same tokens.
//!
//! A cached block is keyed by `(parent cached block, its own tokens)`, so a
//! hit means the whole prefix up to and including that block is identical -
//! no hashing, no collisions. Only full blocks are cached, so a sequence
//! that reuses them only ever writes KV into blocks of its own.
//!
//! The cache holds one allocator reference per cached block. A block is
//! evictable when that reference is the only one (no running sequence uses
//! it) and no cached block extends it (leaf), least recently used first.
//! Evicting only leaves keeps every key's parent id valid: a parent id is
//! never freed and reused for a different prefix while a child refers to it.

use std::collections::HashMap;

use llm_core::adapter::AdapterMix;
use llm_core::types::{BlockId, TokenId};

/// `(parent block, namespace, tokens)`. The namespace (the adapters and their
/// weights) is only set on root blocks: children are already unique
/// through their parent block.
type Key = (Option<BlockId>, AdapterMix, Vec<TokenId>);

fn key(parent: Option<BlockId>, ns: &AdapterMix, tokens: &[TokenId]) -> Key {
    (parent, if parent.is_none() { ns.clone() } else { AdapterMix::default() }, tokens.to_vec())
}

struct Entry {
    key: Key,
    children: usize,
    last_used: u64,
}

#[derive(Default)]
pub struct PrefixCache {
    by_key: HashMap<Key, BlockId>,
    blocks: HashMap<BlockId, Entry>,
    clock: u64,
}

/// Result of offering a full block to the cache.
#[derive(Debug, PartialEq, Eq)]
pub enum Registered {
    /// Newly cached: the caller must give the cache one allocator reference.
    Inserted,
    /// This exact block is already cached under this key.
    AlreadyCached,
    /// The same prefix is cached in a different block (computed twice
    /// concurrently); this sequence's later blocks can't chain from it.
    Duplicate,
}

impl PrefixCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cached blocks covering the longest prefix of `tokens` made of whole
    /// blocks, leaving at least one token uncached (its logits are needed).
    /// Takes no references; the caller does.
    /// `ns` separates prefixes computed by different weights (adapters).
    pub fn lookup(&mut self, tokens: &[TokenId], block_size: usize, ns: &AdapterMix) -> Vec<BlockId> {
        let full = tokens.len().saturating_sub(1) / block_size;
        let mut hits = Vec::new();
        let mut parent = None;
        for chunk in tokens.chunks_exact(block_size).take(full) {
            let Some(&b) = self.by_key.get(&key(parent, ns, chunk)) else { break };
            hits.push(b);
            parent = Some(b);
        }
        self.clock += 1;
        for b in &hits {
            if let Some(e) = self.blocks.get_mut(b) {
                e.last_used = self.clock;
            }
        }
        hits
    }

    /// Offers `block` (holding exactly `tokens`, after `parent`) to the cache.
    pub fn register(&mut self, parent: Option<BlockId>, ns: &AdapterMix, tokens: &[TokenId], block: BlockId) -> Registered {
        let key = key(parent, ns, tokens);
        if let Some(&existing) = self.by_key.get(&key) {
            return if existing == block { Registered::AlreadyCached } else { Registered::Duplicate };
        }
        if self.blocks.contains_key(&block) {
            // A cached block can't hold two different prefixes.
            return Registered::Duplicate;
        }
        if let Some(p) = parent {
            match self.blocks.get_mut(&p) {
                Some(e) => e.children += 1,
                // Parent was never cached (or is gone): nothing to chain from.
                None => return Registered::Duplicate,
            }
        }
        self.clock += 1;
        self.by_key.insert(key.clone(), block);
        self.blocks.insert(block, Entry { key, children: 0, last_used: self.clock });
        Registered::Inserted
    }

    /// The least recently used evictable block, removed from the cache. The
    /// caller drops the cache's allocator reference. `is_unused(b)` reports
    /// whether the cache holds the only reference to `b`.
    pub fn evict(&mut self, is_unused: impl Fn(BlockId) -> bool) -> Option<BlockId> {
        let victim = self
            .blocks
            .iter()
            .filter(|(&b, e)| e.children == 0 && is_unused(b))
            .min_by_key(|(_, e)| e.last_used)
            .map(|(&b, _)| b)?;
        let entry = self.blocks.remove(&victim)?;
        self.by_key.remove(&entry.key);
        if let Some(p) = entry.key.0 {
            if let Some(pe) = self.blocks.get_mut(&p) {
                pe.children = pe.children.saturating_sub(1);
            }
        }
        Some(victim)
    }

    /// Number of cached blocks.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ns(adapter: u32) -> AdapterMix {
        if adapter == 0 { AdapterMix::default() } else { AdapterMix::one(adapter) }
    }

    #[test]
    fn hits_whole_blocks_and_leaves_a_token_to_compute() {
        let mut c = PrefixCache::new();
        let t: Vec<TokenId> = (0..10).collect();
        assert_eq!(c.register(None, &ns(0), &t[0..4], 7), Registered::Inserted);
        assert_eq!(c.register(Some(7), &ns(0), &t[4..8], 3), Registered::Inserted);
        assert_eq!(c.lookup(&t, 4, &ns(0)), vec![7, 3]);
        // 8 tokens = exactly two blocks: the last must be recomputed.
        assert_eq!(c.lookup(&t[..8], 4, &ns(0)), vec![7]);
        // Diverging second block: only the first is shared.
        let mut u = t.clone();
        u[5] = 99;
        assert_eq!(c.lookup(&u, 4, &ns(0)), vec![7]);
        // Same tokens under a different parent never match.
        assert_eq!(c.lookup(&t[4..], 4, &ns(0)), Vec::<BlockId>::new());
    }

    #[test]
    fn duplicates_are_reported_not_cached() {
        let mut c = PrefixCache::new();
        assert_eq!(c.register(None, &ns(0), &[1, 2], 5), Registered::Inserted);
        assert_eq!(c.register(None, &ns(0), &[1, 2], 5), Registered::AlreadyCached);
        assert_eq!(c.register(None, &ns(0), &[1, 2], 6), Registered::Duplicate);
        assert_eq!(c.register(None, &ns(0), &[3, 4], 5), Registered::Duplicate);
        assert_eq!(c.register(Some(42), &ns(0), &[3, 4], 8), Registered::Duplicate);
        // Another adapter's identical prompt is a different prefix.
        assert_eq!(c.register(None, &ns(7), &[1, 2], 6), Registered::Inserted);
        assert_eq!(c.lookup(&[1, 2, 0], 2, &ns(7)), vec![6]);
        assert_eq!(c.lookup(&[1, 2, 0], 2, &ns(0)), vec![5]);
        // So is the same adapter at another weight.
        let half = AdapterMix::new([(7, 0.5)]).unwrap_or_default();
        assert_eq!(c.lookup(&[1, 2, 0], 2, &half), Vec::<BlockId>::new());
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn evicts_unused_leaves_least_recently_used_first() {
        let mut c = PrefixCache::new();
        c.register(None, &ns(0), &[1], 1);
        c.register(Some(1), &ns(0), &[2], 2);
        c.register(None, &ns(0), &[9], 9);
        c.lookup(&[9, 0], 1, &ns(0)); // touch 9
        // 1 has a child; 2 is the LRU leaf.
        assert_eq!(c.evict(|_| true), Some(2));
        // In-use blocks are skipped.
        assert_eq!(c.evict(|b| b != 1), Some(9));
        assert_eq!(c.evict(|b| b != 1), None);
        assert_eq!(c.evict(|_| true), Some(1));
        assert!(c.is_empty());
        assert_eq!(c.lookup(&[1, 2, 3], 1, &ns(0)), Vec::<BlockId>::new());
    }
}
