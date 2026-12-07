//! Paged attention over the KV cache (CUDA graph-paged, flash, host).

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn exec_attention(
        &self,
        st: &Step<'_>,
        _rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { batch, meta, paged_step, kv_cache, .. } = *st;
        match op {
            Operator::PagedAttention { q, k, v, output, layer_idx, n_heads: _, n_kv_heads: _, head_dim: _ } => {
                let q_t = ctx.get(q)?;

                let (b_sz, seq_len, q_dim) = q_t.dims3()?;
                
                let head_dim = meta.get_head_dim(*layer_idx);
                let layer_n_heads = q_dim / head_dim;
                let layer_head_dim = head_dim;
                
                let q_4d = q_t.reshape((b_sz, seq_len, layer_n_heads, layer_head_dim))?;

                let is_shared = meta.is_kv_shared(*layer_idx);
                let q_dev = q_4d.device();

                {
                    let mut seq_blocks_map = self.seq_blocks.lock();
                    for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
                        seq_blocks_map.insert(seq_id, batch.block_tables[i].clone());
                    }
                }

                let is_quantized = self.kv_config.dtype == KvDtype::Q8 || self.kv_config.dtype == KvDtype::Q4;
                let r_tensor = if is_quantized {
                    Some(self.get_hadamard(head_dim, q_4d.dtype(), q_dev)?)
                } else {
                    None
                };

                let q_4d_rotated = if let Some(ref r) = r_tensor {
                    q_4d.reshape(((), head_dim))?.matmul(r)?.reshape(q_4d.dims())?
                } else {
                    q_4d.clone()
                };

                let (k_4d, v_4d, n_kv_heads) = if !is_shared {
                    let k_t = ctx.get(k)?;
                    let v_t = ctx.get(v)?;
                    let (_, _, k_dim) = k_t.dims3()?;
                    let n_kv_heads = k_dim / head_dim;
                    let k_4d = k_t.reshape((b_sz, seq_len, n_kv_heads, layer_head_dim))?;
                    let mut v_4d = v_t.reshape((b_sz, seq_len, n_kv_heads, layer_head_dim))?;
                    if meta.ple_dim.is_some() {
                        v_4d = rms_norm_no_scale(&v_4d, meta.rms_norm_eps as f64)?;
                    }
                    
                    let k_4d_rotated = if let Some(ref r) = r_tensor {
                        k_4d.reshape(((), head_dim))?.matmul(r)?.reshape(k_4d.dims())?
                    } else {
                        k_4d
                    };
                    (Some(k_4d_rotated), Some(v_4d), n_kv_heads)
                } else {
                    (None, None, meta.n_kv_heads)
                };

                let mut gpu_cache = self.gpu_kv_cache.lock();
                let block_size = self.kv_config.block_size;

                // Loop-invariant (same for every sequence this layer processes this
                // step) - hoisted out of the per-sequence loop below, where they used
                // to be recomputed on every iteration for no reason.
                let src_layer = if is_shared {
                    meta.get_kv_source_layer(*layer_idx)
                } else {
                    *layer_idx
                };
                let n_rep = layer_n_heads / n_kv_heads;
                let window_len = meta.get_sliding_window_len(*layer_idx);
                let softmax_scale = if let Some(s) = meta.attention_scale {
                    s
                } else if meta.ple_dim.is_some() {
                    1.0
                } else {
                    (1.0 / (layer_head_dim as f64).sqrt()) as f32
                };

                let att_out_flat = if let Some(ps) = paged_step {
                    let pool = {
                        let mut pools = self.paged_kv_pools.lock();
                        let need = ps.max_block + 1;
                        let cur = pools.get(&src_layer).map(|p| p.blocks()).transpose()?.unwrap_or(0);
                        if cur < need {
                            // Grow by doubling; existing pages are copied once.
                            let cap = need.next_power_of_two().max(256);
                            let q8 = self.kv_config.dtype == KvDtype::Q8;
                            let grown = flash_paged::PagedPool::zeros(cap, n_kv_heads, layer_head_dim, self.compute_dtype, q8, q_dev)?;
                            if let Some(old) = pools.get(&src_layer) {
                                grown.copy_from(old)?;
                            }
                            pools.insert(src_layer, grown);
                            self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        }
                        pools.get(&src_layer).cloned().ok_or_else(|| anyhow!("paged KV pool for layer {src_layer} missing"))?
                    };
                    if let (Some(k4), Some(v4)) = (k_4d.as_ref(), v_4d.as_ref()) {
                        let d = n_kv_heads * layer_head_dim;
                        pool.write(&ps.slots, &k4.reshape((seq_len, d))?, &v4.reshape((seq_len, d))?)?;
                    }
                    let q3 = q_4d_rotated.squeeze(0)?;
                    let out = pool.attention(&q3, ps, softmax_scale, window_len)?;
                    out.reshape((seq_len, layer_n_heads * layer_head_dim))?
                } else {
                for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
                    let block_table = &batch.block_tables[i];
                    let offset = kv_cache.get_seq_len(seq_id);
                    // `q_4d`/`k_4d`/`v_4d` are packed as `(1, total_tokens, ...)` (see the
                    // `input_ids` construction earlier in `forward_pass`), so this
                    // sequence's slice of the token axis is `cu_seqlens[i]..cu_seqlens[i+1]`
                    // — NOT `narrow(0, i, 1)`, which would assume (incorrectly, whenever
                    // sequences in this batch have different lengths) that dim 0 is a
                    // per-sequence batch axis of matching uniform length.
                    let tok_start = batch.cu_seqlens[i] as usize;
                    let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;

                    if !is_shared {
                        // `k_4d`/`v_4d` are `Some(..)` exactly when `!is_shared` (see the
                        // construction above), so both are guaranteed populated here.
                        let k_4d_val = k_4d.as_ref().unwrap();
                        let v_4d_val = v_4d.as_ref().unwrap();
                        let k_i = k_4d_val.narrow(1, tok_start, this_seq_len)?;
                        let v_i = v_4d_val.narrow(1, tok_start, this_seq_len)?;

                        let mut t_start = 0;
                        while t_start < this_seq_len {
                            let abs_idx = offset + t_start;
                            let block_idx = abs_idx / block_size;
                            let start_block_offset = abs_idx % block_size;
                            let block_id = *block_table.get(block_idx).ok_or_else(|| anyhow!(
                                "block_idx {} out of range for this sequence's block_table \
                                 (len={}) — scheduler/backend KV-allocation mismatch",
                                block_idx, block_table.len()
                            ))?;

                            let chunk_len = std::cmp::min(this_seq_len - t_start, block_size - start_block_offset);
                            let t_end = t_start + chunk_len;
                            
                            let k_chunk = k_i.narrow(1, t_start, chunk_len)?;
                            let v_chunk = v_i.narrow(1, t_start, chunk_len)?;
                            
                            // `HashMap::entry(..).or_insert_with(..)` requires an infallible
                            // closure, but `Tensor::zeros` can fail (e.g. allocation
                            // failure), so we build the entry fallibly outside of
                            // `or_insert_with` and propagate any error via `?` instead of
                            // unwrapping inside the closure.
                            if !gpu_cache.contains_key(&(*layer_idx, block_id)) {
                                let dev = q_dev;
                                let dtype = self.kv_config.dtype;
                                let comp_dtype = self.compute_dtype;

                                let (k_block, k_scale) = if dtype == KvDtype::Q8 || dtype == KvDtype::Q4 {
                                    let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), DType::U8, dev)?;
                                    let s = Tensor::zeros((1, block_size, n_kv_heads, 1), comp_dtype, dev)?;
                                    (d, Some(s))
                                } else {
                                    let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), comp_dtype, dev)?;
                                    (d, None)
                                };

                                let (v_block, v_scale) = if dtype == KvDtype::Q8 || dtype == KvDtype::Q4 {
                                    let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), DType::U8, dev)?;
                                    let s = Tensor::zeros((1, block_size, n_kv_heads, 1), comp_dtype, dev)?;
                                    (d, Some(s))
                                } else {
                                    let d = Tensor::zeros((1, block_size, n_kv_heads, head_dim), comp_dtype, dev)?;
                                    (d, None)
                                };

                                gpu_cache.insert(
                                    (*layer_idx, block_id),
                                    BlockData { k: k_block, k_scale, v: v_block, v_scale },
                                );
                            }
                            let block_data = gpu_cache
                                .get_mut(&(*layer_idx, block_id))
                                .ok_or_else(|| anyhow!("Block ID {} for layer {} was just inserted but is missing", block_id, layer_idx))?;
                            
                            if self.kv_config.dtype == KvDtype::Q8 || self.kv_config.dtype == KvDtype::Q4 {
                                // Cast to compute_dtype before quantizing (dequantize() returns F32)
                                let k_chunk_cast = k_chunk.to_dtype(self.compute_dtype)?;
                                let v_chunk_cast = v_chunk.to_dtype(self.compute_dtype)?;
                                let (q_k, q_k_scale) = quantize(&k_chunk_cast, self.kv_config.dtype, self.compute_dtype)?;
                                let (q_v, q_v_scale) = quantize(&v_chunk_cast, self.kv_config.dtype, self.compute_dtype)?;
                                
                                // `k_scale`/`v_scale` are always `Some` for Q8/Q4 blocks:
                                // they are created `Some` above whenever `dtype` is Q8/Q4
                                // (this same branch condition), and never reset to `None`.
                                block_data.k = update_block_tensor(&block_data.k, &q_k, start_block_offset, chunk_len)?;
                                block_data.k_scale = Some(update_block_tensor(block_data.k_scale.as_ref().unwrap(), &q_k_scale, start_block_offset, chunk_len)?);

                                block_data.v = update_block_tensor(&block_data.v, &q_v, start_block_offset, chunk_len)?;
                                block_data.v_scale = Some(update_block_tensor(block_data.v_scale.as_ref().unwrap(), &q_v_scale, start_block_offset, chunk_len)?);
                            } else {
                                // Ensure dtype matches the initialized block (F16 on Metal/CUDA, F32 on CPU)
                                let k_chunk_cast = if k_chunk.dtype() != self.compute_dtype {
                                    k_chunk.to_dtype(self.compute_dtype)?
                                } else {
                                    k_chunk
                                };
                                let v_chunk_cast = if v_chunk.dtype() != self.compute_dtype {
                                    v_chunk.to_dtype(self.compute_dtype)?
                                } else {
                                    v_chunk
                                };
                                block_data.k = update_block_tensor(&block_data.k, &k_chunk_cast, start_block_offset, chunk_len)?;
                                block_data.v = update_block_tensor(&block_data.v, &v_chunk_cast, start_block_offset, chunk_len)?;
                            }
                            
                            t_start = t_end;
                        }
                    }
                }

                // Per-sequence KV history fetch - ALWAYS runs (both the fused flash
                // path and the old per-sequence loop below consume this), so this is
                // now the one, shared place this lookup/extend happens instead of being
                // duplicated per path.
                // Per-sequence token-major history `[total, n_kv, d]` (see
                // `kv_cache::KvHistory`): extended in place by this step's
                // new tokens, rebuilt from the block store on a miss.
                // KV-shared layers read the history their source layer
                // already extended this step.
                let mut per_seq_hist: Vec<(Tensor, Tensor, usize)> = Vec::with_capacity(batch.seq_ids.len());
                let mut hist_cache = self.kv_history_cache.lock();
                for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
                    let offset = kv_cache.get_seq_len(seq_id);
                    let tok_start = batch.cu_seqlens[i] as usize;
                    let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;
                    let total_len = offset + this_seq_len;
                    let key = (seq_id, src_layer);
                    let hist_len = hist_cache.get(&key).map(|h| h.len());
                    let fresh = match (hist_len, &k_4d, &v_4d) {
                        (Some(len), _, _) if len == total_len => true,
                        (Some(len), Some(k4), Some(v4)) if len == offset && !is_shared => {
                            let mut k_i = k4.narrow(1, tok_start, this_seq_len)?;
                            let mut v_i = v4.narrow(1, tok_start, this_seq_len)?;
                            if is_quantized {
                                // Same quantize/dequantize round trip the block
                                // store applies, so history == stored values.
                                let dt = self.kv_config.dtype;
                                let (qk, sk) = quantize(&k_i.to_dtype(self.compute_dtype)?, dt, self.compute_dtype)?;
                                let (qv, sv) = quantize(&v_i.to_dtype(self.compute_dtype)?, dt, self.compute_dtype)?;
                                k_i = dequantize(&qk, &sk, dt, self.compute_dtype)?;
                                v_i = dequantize(&qv, &sv, dt, self.compute_dtype)?;
                            }
                            if let Some(h) = hist_cache.get_mut(&key) {
                                h.append(&k_i.squeeze(0)?, &v_i.squeeze(0)?)?;
                            }
                            true
                        }
                        _ => false,
                    };
                    if !fresh {
                        let h = rebuild_history(
                            &gpu_cache, src_layer, &batch.block_tables[i], total_len,
                            block_size, self.kv_config.dtype, self.compute_dtype,
                        )?;
                        hist_cache.insert(key, h);
                    }
                    let (k_h, v_h) = hist_cache
                        .get(&key)
                        .ok_or_else(|| anyhow!("KV history for seq {seq_id} layer {src_layer} missing"))?
                        .view()?;
                    per_seq_hist.push((k_h, v_h, total_len));
                }
                drop(hist_cache);

                // Fused, batched attention (see `flash_paged`'s module doc) - one kernel
                // call for the WHOLE batch instead of the per-sequence loop below, using
                // the SAME cached per-sequence histories just computed above (so this has
                // the same memory/compute footprint as the existing per-sequence loop per
                // step, not an extra from-scratch gather of every physical block every
                // step - an earlier version of this code did that and regressed badly at
                // higher concurrency). `is_eligible` is a deterministic function of KV
                // dtype/device, decided once per layer - never a silent "try, then fall
                // back on failure" path. `None` means "not applicable here", not an
                // error; an `Err` once eligible propagates as a real failure.
                let flash_args = flash_paged::FlashPagedArgs {
                    q: &q_4d_rotated,
                    head_dim: layer_head_dim,
                    cu_seqlens: &batch.cu_seqlens,
                    per_seq_hist: &per_seq_hist,
                    softmax_scale,
                    window_len,
                };
                let flash_result = flash_paged::try_run(self.kv_config.dtype, q_dev, &flash_args)?;

                let att_out_flat = if let Some(flash_out) = flash_result {
                    // (total_q_tokens, n_heads, head_dim) -> (total_q_tokens, n_heads*head_dim)
                    flash_out.reshape((seq_len, layer_n_heads * layer_head_dim))?
                } else if q_dev.is_cpu() {
                    crate::backends::attention::host_attention(
                        &q_4d_rotated, &batch.cu_seqlens, &per_seq_hist, softmax_scale, window_len,
                    )?
                } else {
                let mut att_outputs = Vec::with_capacity(batch.seq_ids.len());
                for (i, (k_hist, v_hist, total_seq_len)) in per_seq_hist.iter().cloned().enumerate() {
                    let tok_start = batch.cu_seqlens[i] as usize;
                    let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;
                    // History is token-major `[total, n_kv, d]`; this loop works head-major.
                    let k_hist_rep = k_hist.transpose(0, 1)?.contiguous()?;
                    let v_hist_rep = v_hist.transpose(0, 1)?.contiguous()?;

                    // Sliding window is applied to a local view only - the cache above
                    // always holds the full un-windowed history so later steps can keep
                    // extending it correctly.
                    //
                    // Narrowing to one global `window_len` slice is only exact when
                    // this step contributes exactly ONE new token (`this_seq_len == 1`,
                    // true for every decode step): then there is only one query
                    // position, so one shared window start is unambiguous. For a
                    // multi-token chunk (`this_seq_len > 1`) on a CONTINUATION prefill
                    // (`offset > 0`, so `total_seq_len > w` is possible even with
                    // `this_seq_len <= w`), narrowing to the window ending at the
                    // CHUNK's last token would cut off valid history for the chunk's
                    // EARLIER tokens, each of which has its own, smaller, valid window
                    // start - a real bug (confirmed by tracing a concrete case: offset=8,
                    // this_seq_len=5, window=10 narrows to history positions [3..13), but
                    // the chunk's first query at absolute position 8 needs positions
                    // [0..8], missing 0..3 entirely). Also covers the earlier-confirmed
                    // underflow case (`this_seq_len > window_len`, e.g. a single
                    // first-ever prefill longer than the window). Keep the full,
                    // un-narrowed history in both cases and let the mask enforce both
                    // the causal AND window bounds per-query instead.
                    let (k_hist_rep, v_hist_rep, total_seq_len, mask_window) = match window_len {
                        Some(w) if total_seq_len > w && this_seq_len == 1 => {
                            let start_idx = total_seq_len - w;
                            (k_hist_rep.narrow(1, start_idx, w)?, v_hist_rep.narrow(1, start_idx, w)?, w, None)
                        }
                        Some(w) if total_seq_len > w => (k_hist_rep, v_hist_rep, total_seq_len, Some(w)),
                        _ => (k_hist_rep, v_hist_rep, total_seq_len, None),
                    };

                    // `per_seq_hist` now stores UN-repeated (`n_kv_heads`-wide) history
                    // (see where it's populated above) - expand to `n_heads`-wide here,
                    // after windowing (smaller tensor at this point than before it).
                    let k_hist_rep = repeat_kv(k_hist_rep, n_rep)?.contiguous()?;
                    let v_hist_rep = repeat_kv(v_hist_rep, n_rep)?.contiguous()?;

                    let q_i = q_4d_rotated.narrow(1, tok_start, this_seq_len)?.squeeze(0)?;
                    let q_i = q_i.transpose(0, 1)?.contiguous()?; // (n_heads, this_seq_len, head_dim)

                    // Align K dtype to Q for scores matmul
                    let k_hist_rep = if k_hist_rep.dtype() != q_i.dtype() {
                        k_hist_rep.to_dtype(q_i.dtype())?
                    } else {
                        k_hist_rep
                    };

                    let scores = q_i.matmul(&k_hist_rep.transpose(1, 2)?.contiguous()?)?;
                    // Kept as the original f64 division (not the hoisted f32
                    // `softmax_scale`, which exists only because the flash kernel
                    // requires an f32 scale) to avoid an extra precision-narrowing
                    // step in this path.
                    let scores_scaled = if let Some(s) = meta.attention_scale {
                        (scores * (s as f64))?
                    } else if meta.ple_dim.is_some() {
                        scores
                    } else {
                        (scores / (layer_head_dim as f64).sqrt())?
                    };

                    let num_tokens = this_seq_len;
                    // Never underflows: in the narrowed branch above, `w >= this_seq_len`
                    // (`total_seq_len` here is that same `w`) is a match guard; in the
                    // un-narrowed branch, `total_seq_len = offset + this_seq_len`, so
                    // `total_seq_len - num_tokens = offset >= 0`.
                    let seq_len_before = total_seq_len - num_tokens;

                    let scores = if num_tokens > 1 || mask_window.is_some() {
                        let mask = self.get_causal_mask(num_tokens, total_seq_len, seq_len_before, mask_window, scores_scaled.dtype(), q_dev)?;
                        scores_scaled.broadcast_add(&mask)?
                    } else {
                        scores_scaled
                    };

                    let probs = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;
                    // Align V dtype to probs (softmax may upcast to F32 on Metal even with F16 input)
                    let v_hist_rep = if v_hist_rep.dtype() != probs.dtype() {
                        v_hist_rep.to_dtype(probs.dtype())?
                    } else {
                        v_hist_rep
                    };
                    let out_i = probs.matmul(&v_hist_rep)?;
                    let out_i = out_i.transpose(0, 1)?.contiguous()?; // (this_seq_len, n_heads, head_dim)
                    let out_i = out_i.reshape((this_seq_len, layer_n_heads * layer_head_dim))?;
                    att_outputs.push(out_i);
                }

                    // Concatenate along the TOKEN axis (not stack along a batch axis):
                    // each `out_i` has its own `this_seq_len`, which need not match across
                    // sequences in this batch, so `Tensor::stack` (which requires identical
                    // shapes) would panic on a mixed-length batch. Concatenating back-to-back
                    // in `cu_seqlens` order reconstructs the same packed `(1, total_tokens, ..)`
                    // layout as every other tensor flowing through this graph.
                    Tensor::cat(&att_outputs, 0)?
                };

                att_out_flat
                };
                let total_tokens_out = att_out_flat.dim(0)?;
                let mut att_out = att_out_flat.reshape((1, total_tokens_out, layer_n_heads * layer_head_dim))?;
                if let Ok(q_gate) = ctx.get(&format!("layer_{}_q_gate", layer_idx)) {
                    let gate_sig = candle_nn::ops::sigmoid(&q_gate)?;
                    let gate_sig = if gate_sig.dtype() != att_out.dtype() {
                        gate_sig.to_dtype(att_out.dtype())?
                    } else {
                        gate_sig
                    };
                    att_out = att_out.broadcast_mul(&gate_sig)?;
                }
                ctx.insert(output.clone(), att_out);
            }
            Operator::ExtractQGate { input, output_q, output_gate, layer_idx } => {
                let in_t = ctx.get(input)?;
                let (b_sz, seq_len, dim) = in_t.dims3()?;
                let head_dim = meta.get_head_dim(*layer_idx);
                let expected_q = meta.n_heads * head_dim;
                if dim == expected_q * 2 {
                    // Fused [Q, output_gate] per head (e.g. Qwen 3.5 full-attention layers):
                    // layout is (b_sz, seq_len, n_heads, 2, head_dim).
                    let reshaped = in_t.reshape((b_sz, seq_len, meta.n_heads, 2, head_dim))?;
                    let q = reshaped.narrow(3, 0, 1)?.contiguous()?.reshape((b_sz, seq_len, expected_q))?;
                    let gate = reshaped.narrow(3, 1, 1)?.contiguous()?.reshape((b_sz, seq_len, expected_q))?;
                    ctx.insert(output_q.clone(), q);
                    ctx.insert(output_gate.clone(), gate);
                } else {
                    ctx.insert(output_q.clone(), in_t);
                }
            }
            other => return Err(anyhow!("exec_attention: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
