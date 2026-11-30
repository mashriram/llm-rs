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
use crate::types::SeqId;

/// Initial sequence slot capacity (slot 0 is reserved as CUDA-graph scratch).
/// Kept small (4 slots = 1 scratch + 3 concurrent) so large-state SSM models
/// (e.g. 23-layer Mamba-2 at ~46 MB/slot) stay light on 8 GB GPUs and grow
/// geometrically (4 -> 8 -> 16 -> ...) only when concurrency demands it.
const INITIAL_CAPACITY: usize = 4;

/// Manages fixed-address device state pools for all SSM / DeltaNet layers.
pub(crate) struct SsmStatePool {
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
}

impl Default for SsmStatePool {
    fn default() -> Self {
        Self::new()
    }
}

impl SsmStatePool {
    pub(crate) fn new() -> Self {
        // Slot 0 is reserved as scratch; slots 1..INITIAL_CAPACITY are allocatable.
        let free_slots: Vec<usize> = (1..INITIAL_CAPACITY).rev().collect();
        Self {
            capacity: INITIAL_CAPACITY,
            pool_gen: 0,
            seq_to_slot: HashMap::new(),
            free_slots,
            conv_pools: HashMap::new(),
            rec_pools: HashMap::new(),
        }
    }

    pub(crate) fn pool_gen(&self) -> u64 {
        self.pool_gen
    }

    /// Assign (or reuse) a stable slot `>= 1` for each sequence in `seq_ids`.
    /// Newly allocated slots are zeroed in every existing layer pool.
    pub(crate) fn assign_slots(&mut self, seq_ids: &[SeqId]) -> Result<Vec<u32>> {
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
        for slot in newly_assigned {
            for (pool, pad_len, d_conv) in self.conv_pools.values() {
                let z = Tensor::zeros((1, pad_len * d_conv), DType::F32, pool.device())?;
                pool.slice_set(&z, 0, slot)?;
            }
            for (pool, h, p, n) in self.rec_pools.values() {
                let z = Tensor::zeros((1, h * p * n), DType::F32, pool.device())?;
                pool.slice_set(&z, 0, slot)?;
            }
        }
        Ok(slots)
    }

    /// Release a sequence's slot back to the free list.
    pub(crate) fn clear_sequence(&mut self, seq_id: SeqId) {
        if let Some(slot) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(slot);
        }
    }

    /// Ensure the Conv1d pool for `layer_idx` exists and return a handle to it.
    /// Shape: `[capacity, pad_len * d_conv]` (F32).
    pub(crate) fn get_or_init_conv_pool(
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
        let pool = Tensor::zeros((self.capacity, pad_len * d_conv), DType::F32, dev)?;
        self.conv_pools.insert(layer_idx, (pool.clone(), pad_len, d_conv));
        self.pool_gen = self.pool_gen.wrapping_add(1);
        Ok(pool)
    }

    /// Ensure the recurrent matrix state pool for `layer_idx` exists and return a handle.
    /// Shape: `[capacity, n_heads * d_head * d_state]` (F32).
    pub(crate) fn get_or_init_rec_pool(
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
        let pool = Tensor::zeros((self.capacity, n_heads * d_head * d_state), DType::F32, dev)?;
        self.rec_pools.insert(layer_idx, (pool.clone(), n_heads, d_head, d_state));
        self.pool_gen = self.pool_gen.wrapping_add(1);
        Ok(pool)
    }

    /// Double slot capacity and copy existing layer pools into the larger tensors.
    fn grow(&mut self) -> Result<()> {
        let old_cap = self.capacity;
        let new_cap = old_cap * 2;
        for (pool, pad_len, d_conv) in self.conv_pools.values_mut() {
            let new_pool = Tensor::zeros((new_cap, *pad_len * *d_conv), DType::F32, pool.device())?;
            new_pool.slice_set(pool, 0, 0)?;
            *pool = new_pool;
        }
        for (pool, h, p, n) in self.rec_pools.values_mut() {
            let new_pool = Tensor::zeros((new_cap, *h * *p * *n), DType::F32, pool.device())?;
            new_pool.slice_set(pool, 0, 0)?;
            *pool = new_pool;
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
