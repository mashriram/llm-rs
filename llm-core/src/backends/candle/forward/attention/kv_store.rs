//! Where attention K/V lives between steps.
//!
//! * Captured decode uses one slot-addressed [`flash_paged::PagedPool`] per layer.
//! * Otherwise K/V goes to the paged block store (`gpu_kv_cache`, the source
//!   of truth, optionally Q8/Q4) and to a per-sequence contiguous
//!   [`KvHistory`] that attention reads. A history is extended in place
//!   each step and rebuilt from the block store on a miss.

use super::super::super::*;
use super::LayerAttn;

/// One sequence's K/V history `[total, n_kv, d]` and its length.
pub(crate) type SeqHistory = (Tensor, Tensor, usize);

impl CandleBackend {
    /// The layer's paged pool, grown (by doubling) to hold this step's blocks.
    pub(super) fn paged_pool(
        &self,
        la: &LayerAttn,
        ps: &flash_paged::PagedStep,
        dev: &Device,
    ) -> Result<flash_paged::PagedPool> {
        let mut pools = self.paged_kv_pools.lock();
        let need = ps.max_block + 1;
        let cur = pools.get(&la.src_layer).map(|p| p.blocks()).transpose()?.unwrap_or(0);
        if cur < need {
            // Existing pages are copied once per doubling.
            let cap = need.next_power_of_two().max(256);
            let q8 = self.kv_config.dtype == KvDtype::Q8;
            let grown = flash_paged::PagedPool::zeros(cap, la.n_kv_heads, la.head_dim, self.compute_dtype, q8, dev)?;
            if let Some(old) = pools.get(&la.src_layer) {
                grown.copy_from(old)?;
            }
            pools.insert(la.src_layer, grown);
            self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        pools
            .get(&la.src_layer)
            .cloned()
            .ok_or_else(|| anyhow!("paged KV pool for layer {} missing", la.src_layer))
    }

    /// Writes this step's new K/V (`(1, tokens, n_kv, d)`, packed by
    /// `cu_seqlens`) into each sequence's blocks, after its existing tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_kv_blocks(
        &self,
        store: &mut HashMap<(usize, BlockId), BlockData>,
        la: &LayerAttn,
        batch: &BatchInput,
        kv_cache: &RawKvCache,
        k_new: &Tensor,
        v_new: &Tensor,
        dev: &Device,
    ) -> Result<()> {
        let block_size = self.kv_config.block_size;
        for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
            let block_table = &batch.block_tables[i];
            let offset = kv_cache.get_seq_len(seq_id);
            // The token axis is packed: this sequence is `cu_seqlens[i]..cu_seqlens[i+1]`.
            let tok_start = batch.cu_seqlens[i] as usize;
            let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;
            let k_i = k_new.narrow(1, tok_start, this_seq_len)?;
            let v_i = v_new.narrow(1, tok_start, this_seq_len)?;

            let mut t_start = 0;
            while t_start < this_seq_len {
                let abs_idx = offset + t_start;
                let block_idx = abs_idx / block_size;
                let in_block = abs_idx % block_size;
                let block_id = *block_table.get(block_idx).ok_or_else(|| anyhow!(
                    "block_idx {} out of range for this sequence's block_table \
                     (len={}) — scheduler/backend KV-allocation mismatch",
                    block_idx, block_table.len()
                ))?;
                let chunk_len = std::cmp::min(this_seq_len - t_start, block_size - in_block);
                let k_chunk = k_i.narrow(1, t_start, chunk_len)?;
                let v_chunk = v_i.narrow(1, t_start, chunk_len)?;

                let key = (la.layer_idx, block_id);
                if !store.contains_key(&key) {
                    store.insert(key, self.empty_kv_block(la, dev)?);
                }
                let block = store
                    .get_mut(&key)
                    .ok_or_else(|| anyhow!("Block ID {} for layer {} was just inserted but is missing", block_id, la.layer_idx))?;
                self.write_block_chunk(block, &k_chunk, &v_chunk, in_block, chunk_len)?;
                t_start += chunk_len;
            }
        }
        Ok(())
    }

    /// A zeroed block: U8 codes plus per-row scales when quantized, else compute dtype.
    fn empty_kv_block(&self, la: &LayerAttn, dev: &Device) -> Result<BlockData> {
        let shape = (1, self.kv_config.block_size, la.n_kv_heads, la.head_dim);
        let scale_shape = (1, self.kv_config.block_size, la.n_kv_heads, 1);
        let half = || -> Result<(Tensor, Option<Tensor>)> {
            if la.quantized {
                Ok((Tensor::zeros(shape, DType::U8, dev)?, Some(Tensor::zeros(scale_shape, self.compute_dtype, dev)?)))
            } else {
                Ok((Tensor::zeros(shape, self.compute_dtype, dev)?, None))
            }
        };
        let (k, k_scale) = half()?;
        let (v, v_scale) = half()?;
        Ok(BlockData { k, k_scale, v, v_scale })
    }

    /// Stores `chunk_len` tokens at `in_block` within one block, quantizing if needed.
    fn write_block_chunk(
        &self,
        block: &mut BlockData,
        k_chunk: &Tensor,
        v_chunk: &Tensor,
        in_block: usize,
        chunk_len: usize,
    ) -> Result<()> {
        let k_chunk = k_chunk.to_dtype(self.compute_dtype)?;
        let v_chunk = v_chunk.to_dtype(self.compute_dtype)?;
        let dt = self.kv_config.dtype;
        if matches!(dt, KvDtype::Q8 | KvDtype::Q4) {
            let (q_k, k_scale) = quantize(&k_chunk, dt, self.compute_dtype)?;
            let (q_v, v_scale) = quantize(&v_chunk, dt, self.compute_dtype)?;
            let (Some(old_ks), Some(old_vs)) = (block.k_scale.as_ref(), block.v_scale.as_ref()) else {
                return Err(anyhow!("quantized KV block has no scale tensors"));
            };
            let new_ks = update_block_tensor(old_ks, &k_scale, in_block, chunk_len)?;
            let new_vs = update_block_tensor(old_vs, &v_scale, in_block, chunk_len)?;
            block.k = update_block_tensor(&block.k, &q_k, in_block, chunk_len)?;
            block.v = update_block_tensor(&block.v, &q_v, in_block, chunk_len)?;
            block.k_scale = Some(new_ks);
            block.v_scale = Some(new_vs);
        } else {
            block.k = update_block_tensor(&block.k, &k_chunk, in_block, chunk_len)?;
            block.v = update_block_tensor(&block.v, &v_chunk, in_block, chunk_len)?;
        }
        Ok(())
    }

    /// Each sequence's full K/V history for this layer, extended by this step's
    /// tokens (`new_kv`) or rebuilt from the block store. KV-shared layers read
    /// the history their source layer already extended this step.
    pub(super) fn fetch_histories(
        &self,
        store: &HashMap<(usize, BlockId), BlockData>,
        la: &LayerAttn,
        batch: &BatchInput,
        kv_cache: &RawKvCache,
        new_kv: Option<(&Tensor, &Tensor)>,
    ) -> Result<Vec<SeqHistory>> {
        let mut out = Vec::with_capacity(batch.seq_ids.len());
        let mut hist_cache = self.kv_history_cache.lock();
        for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
            let offset = kv_cache.get_seq_len(seq_id);
            let tok_start = batch.cu_seqlens[i] as usize;
            let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;
            let total_len = offset + this_seq_len;
            let key = (seq_id, la.src_layer);
            let fresh = match (hist_cache.get(&key).map(|h| h.len()), new_kv) {
                (Some(len), _) if len == total_len => true,
                (Some(len), Some((k4, v4))) if len == offset && !la.is_shared => {
                    let (k_i, v_i) = self.as_stored(
                        k4.narrow(1, tok_start, this_seq_len)?,
                        v4.narrow(1, tok_start, this_seq_len)?,
                    )?;
                    if let Some(h) = hist_cache.get_mut(&key) {
                        h.append(&k_i.squeeze(0)?, &v_i.squeeze(0)?)?;
                    }
                    true
                }
                _ => false,
            };
            if !fresh {
                let h = rebuild_history(
                    store, la.src_layer, &batch.block_tables[i], total_len,
                    self.kv_config.block_size, self.kv_config.dtype, self.compute_dtype,
                )?;
                hist_cache.insert(key, h);
            }
            let (k_h, v_h) = hist_cache
                .get(&key)
                .ok_or_else(|| anyhow!("KV history for seq {seq_id} layer {} missing", la.src_layer))?
                .view()?;
            out.push((k_h, v_h, total_len));
        }
        Ok(out)
    }

    /// K/V as the block store holds them: the quantize/dequantize round trip
    /// for Q8/Q4, so history equals stored values; unchanged otherwise.
    fn as_stored(&self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
        let dt = self.kv_config.dtype;
        if !matches!(dt, KvDtype::Q8 | KvDtype::Q4) {
            return Ok((k, v));
        }
        let (qk, sk) = quantize(&k.to_dtype(self.compute_dtype)?, dt, self.compute_dtype)?;
        let (qv, sv) = quantize(&v.to_dtype(self.compute_dtype)?, dt, self.compute_dtype)?;
        Ok((dequantize(&qk, &sk, dt, self.compute_dtype)?, dequantize(&qv, &sv, dt, self.compute_dtype)?))
    }
}
