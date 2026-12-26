//! Rotary position embeddings.

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    /// Turns token indices of `seq` into rotary positions, for text tokens:
    /// images before them take up less than one position per token.
    pub(super) fn shift_text_positions(&self, seq: SeqId, positions: &mut [u32]) {
        if self.mrope.is_none() {
            return;
        }
        if let Some(grids) = self.image_grids.lock().get(&seq) {
            for p in positions {
                *p = crate::backends::attention::Mrope::position(grids, *p as usize)[0] as u32;
            }
        }
    }

    pub(super) fn exec_rope(
        &self,
        st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { batch, meta, decode_positions, kv_cache, paged_step, .. } = *st;
        let RangeState { cos_sin_step_cache, angles_kept, .. } = rs;
        let grids = self.image_grids.lock();
        match op {
            Operator::Rope { q, k, output_q, output_k, layer_idx, rope_theta } => {
                let q_t = ctx.get(q)?;
                let k_t = ctx.get(k)?;
                let (b_sz, seq_len, q_dim) = q_t.dims3()?;
                let (_, _, k_dim) = k_t.dims3()?;

                let head_dim = meta.get_head_dim(*layer_idx);
                let layer_n_heads = q_dim / head_dim;
                let layer_n_kv_heads = k_dim / head_dim;
                let layer_head_dim = head_dim;
                let layer_k_head_dim = head_dim;

                let q_4d = q_t.reshape((b_sz, seq_len, layer_n_heads, layer_head_dim))?;
                let k_4d = k_t.reshape((b_sz, seq_len, layer_n_kv_heads, layer_k_head_dim))?;

                let eff_rope_dim = self.rope_dim.filter(|&d| d > 0 && d < head_dim).unwrap_or(head_dim);
                let key = (eff_rope_dim, rope_theta.to_bits());
                let (cos, sin) = match cos_sin_step_cache.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let inv_freq = self.get_inv_freq(eff_rope_dim, *rope_theta, q_4d.device())?;
                        let half_dim = eff_rope_dim / 2;
                        let (c, s) = match decode_positions {
                            Some(pos_gpu) => crate::backends::attention::build_cos_sin_from_positions(b_sz, seq_len, pos_gpu, &inv_freq, q_4d.dtype())?,
                            None => crate::backends::attention::build_cos_sin(b_sz, seq_len, batch, &kv_cache, &inv_freq, q_4d.dtype(), q_4d.device(), self.mrope.as_ref().map(|m| (m, &*grids)))?,
                        };
                        let c = c.reshape((b_sz, seq_len, 1, half_dim))?;
                        let s = s.reshape((b_sz, seq_len, 1, half_dim))?;
                        e.insert((c.clone(), s.clone()));
                        (c, s)
                    }
                };

                if let Some(ps) = paged_step {
                    let blocks = self.pool_blocks(ps.max_block + 1);
                    self.key_centers.lock().observe(*layer_idx, &k_4d)?;
                    if self.compressed_pages() && *rope_theta != 0.0 && angles_kept.insert(key) {
                        self.grow_angles(blocks)?;
                        let mut centers = self.key_centers.lock();
                        // Decode steps write no image tokens, and may be
                        // captured: marks change in prefill steps only.
                        if self.mrope.is_some() && decode_positions.is_none() {
                            centers.mark_pages(&super::super::kv_center::pages_of_step(batch, &kv_cache, &grids))?;
                        }
                        centers.keep_angles(key, &ps.slots, &cos, &sin)?;
                    }
                }

                let (cos, sin) = match self.rope_amplitude(&key) {
                    Some(a) => ((cos * a)?, (sin * a)?),
                    None => (cos, sin),
                };
                let (q_out_4d, k_out_4d) = crate::backends::attention::apply_rope_with_cos_sin_mode(&q_4d, &k_4d, &cos, &sin, *rope_theta, self.use_neox_rope)?;
                let q_out = q_out_4d.reshape((b_sz, seq_len, layer_n_heads * layer_head_dim))?;
                let k_out = k_out_4d.reshape((b_sz, seq_len, layer_n_kv_heads * layer_k_head_dim))?;
                ctx.insert(output_q.clone(), q_out);
                ctx.insert(output_k.clone(), k_out);
            }
            Operator::RopeQ { q, output_q, layer_idx, rope_theta } => {
                let q_t = ctx.get(q)?;
                let (b_sz, seq_len, q_dim) = q_t.dims3()?;

                let head_dim = meta.get_head_dim(*layer_idx);
                let layer_n_heads = q_dim / head_dim;
                let layer_head_dim = head_dim;

                let q_4d = q_t.reshape((b_sz, seq_len, layer_n_heads, layer_head_dim))?;

                let eff_rope_dim = self.rope_dim.filter(|&d| d > 0 && d < head_dim).unwrap_or(head_dim);
                let key = (eff_rope_dim, rope_theta.to_bits());
                let (cos, sin) = match cos_sin_step_cache.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let inv_freq = self.get_inv_freq(eff_rope_dim, *rope_theta, q_4d.device())?;
                        let half_dim = eff_rope_dim / 2;
                        let (c, s) = match decode_positions {
                            Some(pos_gpu) => crate::backends::attention::build_cos_sin_from_positions(b_sz, seq_len, pos_gpu, &inv_freq, q_4d.dtype())?,
                            None => crate::backends::attention::build_cos_sin(b_sz, seq_len, batch, &kv_cache, &inv_freq, q_4d.dtype(), q_4d.device(), self.mrope.as_ref().map(|m| (m, &*grids)))?,
                        };
                        let c = c.reshape((b_sz, seq_len, 1, half_dim))?;
                        let s = s.reshape((b_sz, seq_len, 1, half_dim))?;
                        e.insert((c.clone(), s.clone()));
                        (c, s)
                    }
                };

                let (cos, sin) = match self.rope_amplitude(&key) {
                    Some(a) => ((cos * a)?, (sin * a)?),
                    None => (cos, sin),
                };
                let q_out_4d = crate::backends::attention::apply_rope_q_with_cos_sin_mode(&q_4d, &cos, &sin, *rope_theta, self.use_neox_rope)?;
                let q_out = q_out_4d.reshape((b_sz, seq_len, layer_n_heads * layer_head_dim))?;
                ctx.insert(output_q.clone(), q_out);
            }
            Operator::RopeSkip { q, k, output_q, output_k } => {
                let q_t = ctx.get(q)?;
                let k_t = ctx.get(k)?;
                ctx.insert(output_q.clone(), q_t.clone());
                ctx.insert(output_k.clone(), k_t.clone());
            }
            other => return Err(anyhow!("exec_rope: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
