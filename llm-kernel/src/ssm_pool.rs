//! Fixed-address GPU-resident state pools for recurrent layers (`Mamba2`, `GatedDeltaNet`).
//!
//! Why: per-sequence `HashMap<(SeqId, layer), Tensor>` lookups cannot be captured inside
//! a CUDA graph because the map keys and tensor addresses change per batch. By storing
//! all active sequences' rolling Conv1d and recurrent matrix states in fixed-address
//! device tensors `[capacity, ...]` indexed by a `[batch_size]` u32 `seq_slots` tensor:
//!
//! - Decode gathers all active states in ONE `index_select`, runs the recurrence for
//!   the whole batch in parallel, and scatters updated states back in-place with
//!   `scatter_set` — zero host loops, zero allocations, 100% CUDA-graph capture-safe.
//! - Slot `0` is permanently reserved as a scratch slot used during CUDA graph warmup
//!   and capture so real sequences' recurrent states are never advanced extra times.
//! - Works identically across CUDA, Metal, and CPU.

use std::collections::HashMap;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use crate::SeqId;

/// Initial sequence slot capacity (slot 0 is reserved as CUDA-graph scratch).
/// Kept small (4 slots = 1 scratch + 3 concurrent) so large-state SSM models
/// (e.g. 23-layer Mamba-2 at ~46 MB/slot) stay light on 8 GB GPUs and grow
/// geometrically (4 -> 8 -> 16 -> ...) only when concurrency demands it.
const INITIAL_CAPACITY: usize = 4;

/// Manages fixed-address device state pools for all SSM / DeltaNet layers.
pub struct SsmStatePool {
    capacity: usize,
    /// Monotonically incremented whenever any pool tensor is (re)allocated, so
    /// captured CUDA graphs that baked in old pool pointers invalidate automatically.
    pool_gen: u64,
    seq_to_slot: HashMap<SeqId, usize>,
    free_slots: Vec<usize>,
    /// Per-layer rolling Conv1d state: `[capacity, pad_len * d_conv]` (F32, contiguous).
    conv_pools: HashMap<usize, (Tensor, usize, usize)>,
    /// Per-layer recurrent matrix state: `[capacity, n_heads * d_head * d_state]` (F32, contiguous).
    rec_pools: HashMap<usize, (Tensor, usize, usize, usize)>,
    /// Storage dtype of every state pool. The recurrences compute in F32;
    /// only storage narrows (BF16 halves per-sequence state memory).
    dtype: DType,
    /// Pools replaced by `grow`, kept alive until the owner has synchronized
    /// the device: work already queued (e.g. a launched CUDA graph) may still
    /// read them. Freeing them immediately is a use-after-free race.
    retired: Vec<Tensor>,
}

impl Default for SsmStatePool {
    fn default() -> Self {
        Self::new()
    }
}

impl SsmStatePool {
    pub fn new() -> Self {
        // Slot 0 is reserved as scratch; slots 1..INITIAL_CAPACITY are allocatable.
        let free_slots: Vec<usize> = (1..INITIAL_CAPACITY).rev().collect();
        Self {
            capacity: INITIAL_CAPACITY,
            pool_gen: 0,
            seq_to_slot: HashMap::new(),
            free_slots,
            conv_pools: HashMap::new(),
            rec_pools: HashMap::new(),
            dtype: DType::F32,
            retired: Vec::new(),
        }
    }

    /// Pools replaced by growth that the caller must keep alive until queued
    /// device work has finished; call after synchronizing, then drop them.
    pub fn take_retired(&mut self) -> Vec<Tensor> {
        std::mem::take(&mut self.retired)
    }

    /// Set the storage dtype. Only allowed before any pool exists.
    pub fn set_dtype(&mut self, dtype: DType) -> Result<()> {
        if !self.conv_pools.is_empty() || !self.rec_pools.is_empty() {
            anyhow::bail!("SsmStatePool: dtype must be set before pools are created");
        }
        self.dtype = dtype;
        Ok(())
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Allocated slots (including scratch slot 0).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Sequences currently holding a slot.
    pub fn active(&self) -> usize {
        self.seq_to_slot.len()
    }

    /// Device bytes one slot occupies across every layer's pools (0 until
    /// the first forward pass creates them).
    pub fn bytes_per_slot(&self) -> usize {
        let elems: usize = self.conv_pools.values().map(|(_, p, d)| p * d).sum::<usize>()
            + self.rec_pools.values().map(|(_, h, p, n)| h * p * n).sum::<usize>();
        elems * self.dtype.size_in_bytes()
    }

    pub fn pool_gen(&self) -> u64 {
        self.pool_gen
    }

    /// Assign (or reuse) a stable slot `>= 1` for each sequence in `seq_ids`.
    /// Newly allocated slots are zeroed in every existing layer pool.
    pub fn assign_slots(&mut self, seq_ids: &[SeqId]) -> Result<Vec<u32>> {
        // Grow once, to exactly what this batch needs (per-slot state is large:
        // doubling 64 -> 128 slots for a 65th sequence doubles state memory).
        let new_needed = seq_ids.iter().filter(|s| !self.seq_to_slot.contains_key(s)).count();
        if new_needed > self.free_slots.len() {
            let target = self.capacity + (new_needed - self.free_slots.len());
            self.grow_to(target.div_ceil(8) * 8)?;
        }
        let mut slots = Vec::with_capacity(seq_ids.len());
        let mut newly_assigned = Vec::new();
        for &sid in seq_ids {
            if let Some(&slot) = self.seq_to_slot.get(&sid) {
                slots.push(slot as u32);
            } else {
                let slot = match self.free_slots.pop() {
                    Some(s) => s,
                    None => {
                        self.grow()?;
                        self.free_slots.pop().ok_or_else(|| {
                            anyhow::anyhow!("SsmStatePool: no free slot after grow")
                        })?
                    }
                };
                self.seq_to_slot.insert(sid, slot);
                newly_assigned.push(slot);
                slots.push(slot as u32);
            }
        }
        // Zero any newly allocated slots in existing pools so stale data from a
        // previously freed sequence cannot leak into a new sequence.
        let self_dtype = self.dtype;
        for slot in newly_assigned {
            for (pool, pad_len, d_conv) in self.conv_pools.values() {
                let z = Tensor::zeros((1, pad_len * d_conv), self_dtype, pool.device())?;
                pool.slice_set(&z, 0, slot)?;
            }
            for (pool, h, p, n) in self.rec_pools.values() {
                let z = Tensor::zeros((1, h * p * n), self_dtype, pool.device())?;
                pool.slice_set(&z, 0, slot)?;
            }
        }
        Ok(slots)
    }

    /// Release a sequence's slot back to the free list.
    pub fn clear_sequence(&mut self, seq_id: SeqId) {
        if let Some(slot) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(slot);
        }
    }

    /// Ensure the Conv1d pool for `layer_idx` exists and return a handle to it.
    /// Shape: `[capacity, pad_len * d_conv]` (F32).
    pub fn get_or_init_conv_pool(
        &mut self,
        layer_idx: usize,
        pad_len: usize,
        d_conv: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        if let Some((pool, p, d)) = self.conv_pools.get(&layer_idx) {
            if *p == pad_len && *d == d_conv {
                return Ok(pool.clone());
            }
        }
        let pool = crate::weight_view::kept_zeros((self.capacity, pad_len * d_conv), self.dtype, dev)?;
        self.conv_pools.insert(layer_idx, (pool.clone(), pad_len, d_conv));
        self.pool_gen = self.pool_gen.wrapping_add(1);
        Ok(pool)
    }

    /// Ensure the recurrent matrix state pool for `layer_idx` exists and return a handle.
    /// Shape: `[capacity, n_heads * d_head * d_state]` (F32).
    pub fn get_or_init_rec_pool(
        &mut self,
        layer_idx: usize,
        n_heads: usize,
        d_head: usize,
        d_state: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        if let Some((pool, h, p, n)) = self.rec_pools.get(&layer_idx) {
            if *h == n_heads && *p == d_head && *n == d_state {
                return Ok(pool.clone());
            }
        }
        let pool = crate::weight_view::kept_zeros((self.capacity, n_heads * d_head * d_state), self.dtype, dev)?;
        self.rec_pools.insert(layer_idx, (pool.clone(), n_heads, d_head, d_state));
        self.pool_gen = self.pool_gen.wrapping_add(1);
        Ok(pool)
    }

    /// Double slot capacity and copy existing layer pools into the larger tensors.
    fn grow(&mut self) -> Result<()> {
        let c = self.capacity;
        self.grow_to(c + c.max(8))
    }

    fn grow_to(&mut self, new_cap: usize) -> Result<()> {
        let self_dtype = self.dtype;
        let old_cap = self.capacity;
        if new_cap <= old_cap {
            return Ok(());
        }
        // Every larger pool exists before the first is swapped in: running out
        // of memory half way must not leave pools of two sizes behind.
        let enlarge = |pool: &Tensor| -> Result<Tensor> {
            let new_pool = crate::weight_view::kept_zeros((new_cap, pool.dim(1)?), self_dtype, pool.device())?;
            new_pool.slice_set(pool, 0, 0)?;
            Ok(new_pool)
        };
        let conv = self.conv_pools.values().map(|(pool, ..)| enlarge(pool)).collect::<Result<Vec<_>>>()?;
        let rec = self.rec_pools.values().map(|(pool, ..)| enlarge(pool)).collect::<Result<Vec<_>>>()?;
        // `values` and `values_mut` visit an unchanged map in the same order.
        let pools = self.conv_pools.values_mut().map(|(pool, ..)| pool).chain(self.rec_pools.values_mut().map(|(pool, ..)| pool));
        for (pool, new_pool) in pools.zip(conv.into_iter().chain(rec)) {
            self.retired.push(std::mem::replace(pool, new_pool));
        }
        for s in (old_cap..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.capacity = new_cap;
        self.pool_gen = self.pool_gen.wrapping_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assign_and_reuse_slots_skips_scratch_zero() -> Result<()> {
        let mut pool = SsmStatePool::new();
        let s = pool.assign_slots(&[10, 20])?;
        assert_eq!(s, vec![1, 2]);
        assert_eq!(pool.assign_slots(&[10])?, vec![1]);
        pool.clear_sequence(10);
        let s2 = pool.assign_slots(&[30])?;
        assert_eq!(s2, vec![1]);
        Ok(())
    }

    #[test]
    fn scatter_set_updates_pool_in_place() -> Result<()> {
        let mut pool = SsmStatePool::new();
        let dev = Device::Cpu;
        let conv = pool.get_or_init_conv_pool(0, 3, 4, &dev)?;
        let slots = Tensor::new(&[1u32, 2u32], &dev)?;
        let idx = slots.unsqueeze(1)?.broadcast_as((2, 12))?.contiguous()?;
        let vals = Tensor::ones((2, 12), DType::F32, &dev)?;
        conv.scatter_set(&idx, &vals, 0)?;
        let gathered = conv.index_select(&slots, 0)?;
        let sum: f32 = gathered.sum_all()?.to_scalar()?;
        assert!((sum - 24.0).abs() < 1e-5);
        // Slot 0 (scratch) must still be untouched zeros.
        let z_sum: f32 = conv.narrow(0, 0, 1)?.sum_all()?.to_scalar()?;
        assert!(z_sum.abs() < 1e-6);
        Ok(())
    }
}

#[cfg(test)]
mod growth_tests {
    use super::*;

    #[test]
    fn grows_once_to_what_the_batch_needs_and_keeps_state() -> Result<()> {
        let mut pool = SsmStatePool::new();
        let dev = Device::Cpu;
        let rec = pool.get_or_init_rec_pool(0, 1, 2, 2, &dev)?;
        let s = pool.assign_slots(&[1, 2])?;
        rec.slice_set(&Tensor::ones((1, 4), DType::F32, &dev)?, 0, s[0] as usize)?;
        let ids: Vec<SeqId> = (1..=65).collect();
        let slots = pool.assign_slots(&ids)?;
        assert_eq!(slots[0], s[0], "existing sequence keeps its slot");
        assert_eq!(pool.capacity, 72, "65 sequences + scratch -> 66, rounded to 72 (not 128)");
        assert_eq!(pool.take_retired().len(), 1, "old pool retired, not freed");
        let rec2 = pool.get_or_init_rec_pool(0, 1, 2, 2, &dev)?;
        let kept: f32 = rec2.narrow(0, s[0] as usize, 1)?.sum_all()?.to_scalar()?;
        assert_eq!(kept, 4.0, "state copied across growth");
        let uniq: std::collections::HashSet<u32> = slots.iter().copied().collect();
        assert_eq!(uniq.len(), 65);
        assert!(!uniq.contains(&0), "scratch slot 0 never assigned");
        Ok(())
    }

    /// A pool that cannot grow leaves every pool, and the capacity, as before.
    #[test]
    fn failed_growth_changes_nothing() -> Result<()> {
        let mut pool = SsmStatePool::new();
        let dev = Device::Cpu;
        pool.get_or_init_conv_pool(0, 3, 4, &dev)?;
        let (cap, gen, free) = (pool.capacity, pool.pool_gen, pool.free_slots.len());
        // Rank 1: enlarging it fails, after the convolution pool's turn.
        pool.rec_pools.insert(0, (Tensor::zeros(cap, DType::F32, &dev)?, 1, 1, 1));
        assert!(pool.grow().is_err());
        assert_eq!(pool.conv_pools[&0].0.dim(0)?, cap);
        assert_eq!((pool.capacity, pool.pool_gen, pool.free_slots.len()), (cap, gen, free));
        assert!(pool.take_retired().is_empty());
        Ok(())
    }
}
