//! What compressed KV pages leave out of the keys (see
//! `llm_kernel::paged_compressed`).
//!
//! The mean key of every KV head, before RoPE, is measured once at load by
//! running a few fixed token ids through the model. The same run checks the
//! format: if 4-bit pages change the model's predictions too much, automatic
//! selection falls back to int8. Nothing here depends on the model's name.

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor, D};
use std::collections::HashMap;

use super::CandleBackend;
use crate::backends::attention::{ImageGrid, RawKvCache};
use crate::graph::{ComputeGraph, Operator};
use crate::types::*;
use llm_kernel::flash_paged::PAGED_BLOCK_SIZE as PAGE;
use llm_kernel::paged_compressed::{Angles, Center};

/// Rotary dimensions and the bits of theta: what one set of angles depends on.
type RopeKey = (usize, u32);

/// Mean divergence (nats) between predictions with 4-bit and exact KV above
/// which automatic selection does not use 4-bit pages.
const MOST_DIVERGENCE: f32 = 0.25;

#[derive(Default)]
pub(super) struct KeyCenters {
    /// Rotary embedding applied to each layer's keys (absent: none).
    rope_of: HashMap<usize, RopeKey>,
    /// Mean key per KV head before RoPE, `[n_kv, head_dim]` F32, by layer.
    means: HashMap<usize, Tensor>,
    /// Angles of every cached slot, shared by all layers with the same rotary
    /// embedding.
    angles: HashMap<RopeKey, Angles>,
    /// Pages whose positions are not consecutive, as on the device.
    uneven: Vec<u32>,
    /// Set while the means are being measured.
    measuring: bool,
}

impl KeyCenters {
    pub fn new(graph: &ComputeGraph, meta: &ModelMeta, rope_dim: Option<usize>) -> Self {
        let rope_of = graph
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::Rope { layer_idx, rope_theta, .. } if *rope_theta != 0.0 => {
                    let head_dim = meta.get_head_dim(*layer_idx);
                    let dims = rope_dim.filter(|&d| d > 0 && d < head_dim).unwrap_or(head_dim);
                    Some((*layer_idx, (dims, rope_theta.to_bits())))
                }
                _ => None,
            })
            .collect();
        Self { rope_of, ..Default::default() }
    }

    /// Records a layer's keys `[1, tokens, n_kv, head_dim]` as they enter RoPE.
    pub fn observe(&mut self, layer: usize, k: &Tensor) -> Result<()> {
        if self.measuring {
            self.means.insert(layer, k.to_dtype(DType::F32)?.mean(1)?.squeeze(0)?.contiguous()?);
        }
        Ok(())
    }

    /// [`Self::observe`] for a layer without RoPE, from the keys it stores.
    pub fn observe_unrotated(&mut self, layer: usize, k: &Tensor) -> Result<()> {
        if self.measuring && !self.rope_of.contains_key(&layer) {
            self.observe(layer, k)?;
        }
        Ok(())
    }

    /// Makes room for the angles of `blocks` pages. Only compressed storage has
    /// means. `inv_freq`: radians per position of each pair of a rotary embedding.
    pub fn grow(&mut self, blocks: usize, dtype: DType, dev: &Device, inv_freq: impl Fn(RopeKey) -> Result<Tensor>) -> Result<()> {
        if self.means.is_empty() || self.measuring {
            return Ok(());
        }
        let slots = blocks * PAGE;
        self.uneven.resize(self.uneven.len().max(blocks), 0);
        for &key in self.rope_of.values() {
            let old = self.angles.get(&key);
            if old.map_or(Ok(0), |a| a.table.dim(1))? >= slots {
                continue;
            }
            let table = Tensor::zeros((2, slots, key.0 / 2), dtype, dev)?;
            let turns = match old {
                Some(old) => {
                    table.slice_set(&old.table, 1, 0)?;
                    old.turns.clone()
                }
                None => turns(&inv_freq(key)?, key.0 / 2, dev)?,
            };
            let uneven = Tensor::from_slice(&self.uneven[..blocks], blocks, dev)?;
            self.angles.insert(key, Angles { table, turns, uneven });
        }
        Ok(())
    }

    /// Records which of the pages this step writes hold tokens (of images)
    /// whose positions are not consecutive.
    pub fn mark_pages(&mut self, marks: &[(BlockId, bool)]) -> Result<()> {
        let mut changed = false;
        for &(block, uneven) in marks {
            let Some(m) = self.uneven.get_mut(block as usize) else { continue };
            changed |= *m != uneven as u32;
            *m = uneven as u32;
        }
        if changed {
            for a in self.angles.values() {
                let n = a.uneven.dim(0)?;
                a.uneven.slice_set(&Tensor::from_slice(&self.uneven[..n], n, a.uneven.device())?, 0, 0)?;
            }
        }
        Ok(())
    }

    /// Keeps this step's angles (`cos`, `sin`: one row per token) at `slots`.
    pub fn keep_angles(&self, key: RopeKey, slots: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<()> {
        let Some(a) = self.angles.get(&key) else { return Ok(()) };
        let rows = (slots.elem_count(), key.0 / 2);
        let half = |i| a.table.narrow(0, i, 1)?.squeeze(0);
        llm_kernel::fused_step::kv_write(&half(0)?, &half(1)?, slots, &cos.reshape(rows)?, &sin.reshape(rows)?)
    }

    /// The offset of `layer`'s stored keys, once measured.
    pub fn of(&self, layer: usize, half_split: bool) -> Option<Center> {
        let mean = self.means.get(&layer)?.clone();
        let rope = match self.rope_of.get(&layer) {
            Some(key) => Some(self.angles.get(key)?.clone()),
            None => None,
        };
        Some(Center { mean, rope, half_split })
    }
}

/// cos and sin of every pair's angle over the positions of one page.
fn turns(inv_freq: &Tensor, pairs: usize, dev: &Device) -> Result<Tensor> {
    let freq = inv_freq.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    if freq.len() != pairs {
        return Err(anyhow!("rotary embedding: {} frequencies for {pairs} pairs", freq.len()));
    }
    let angles = || (0..PAGE).flat_map(|r| freq.iter().map(move |&f| r as f64 * f as f64));
    let values: Vec<f32> = angles().map(|a| a.cos() as f32).chain(angles().map(|a| a.sin() as f32)).collect();
    Ok(Tensor::from_vec(values, (2, PAGE, pairs), dev)?)
}

/// The pages this step writes, and whether an image has tokens in them.
pub(super) fn pages_of_step(batch: &BatchInput, kv_cache: &RawKvCache, grids: &HashMap<SeqId, Vec<ImageGrid>>) -> Vec<(BlockId, bool)> {
    let mut pages = Vec::new();
    for (i, seq) in batch.seq_ids.iter().enumerate() {
        let new = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;
        let before = kv_cache.get_seq_len(*seq);
        let images = grids.get(seq).map_or(&[][..], Vec::as_slice);
        for page in before / PAGE..(before + new).div_ceil(PAGE) {
            let uneven = images.iter().any(|g| g.start < (page + 1) * PAGE && g.start + g.rows * g.cols > page * PAGE);
            pages.extend(batch.block_tables[i].get(page).map(|&b| (b, uneven)));
        }
    }
    pages
}

impl CandleBackend {
    /// Pages to allocate for a pool that must hold `need`.
    pub(super) fn pool_blocks(&self, need: usize) -> usize {
        // The measuring run is a few pages long and may hold them uncompressed.
        if self.kv_probe {
            return need;
        }
        let asked = super::kv_budget::requested_tokens().map(|t| t.div_ceil(self.kv_config.block_size));
        match asked {
            Some(all) if need <= all => all,
            _ => super::kv_budget::grown_blocks(need),
        }
    }

    /// Room for the rotary angles of `blocks` pages.
    pub(super) fn grow_angles(&self, blocks: usize) -> Result<()> {
        self.key_centers.lock().grow(blocks, self.compute_dtype, &self.device, |(dims, theta)| {
            self.get_inv_freq(dims, f32::from_bits(theta), &self.device)
        })
    }

    /// Whether KV is stored in compressed pages.
    pub(super) fn compressed_pages(&self) -> bool {
        self.use_paged_kv && matches!(self.kv_config.dtype, KvDtype::Q8 | KvDtype::Q4)
    }

    /// Measures the key means compressed pages need, and what the format costs.
    pub(super) fn center_stored_keys(&mut self) -> Result<()> {
        if !self.compressed_pages() || self.kv_layers.is_empty() {
            return Ok(());
        }
        let dtype = self.kv_config.dtype;
        let chosen = !matches!(std::env::var("LLM_KV_DTYPE").as_deref(), Err(_) | Ok("auto"));
        self.kv_probe = true;
        let run = self.probe_pages(dtype);
        self.kv_probe = false;
        self.key_centers.lock().measuring = false;
        self.key_centers.lock().angles.clear();
        self.drop_kv_pools();
        // A format asked for on one rank is meant for all.
        let mut votes = [run?, chosen as u8 as f32];
        if let Some(tp) = &self.tp {
            tp.all_reduce_sum(&mut votes)?;
            votes[0] /= tp.world_size() as f32;
        }
        let (divergence, chosen) = (votes[0], votes[1] > 0.0);
        // NaN counts as too much.
        let fits = divergence <= MOST_DIVERGENCE;
        println!("  [kv] {dtype:?} pages: predictions differ by {divergence:.4} nats from exact KV");
        if !fits && (chosen || dtype == KvDtype::Q8) {
            tracing::warn!("{dtype:?} KV changes this model's predictions by {divergence:.3} nats; a wider LLM_KV_DTYPE is safer");
        } else if !fits {
            println!("  [kv] too much for this model -> int8 KV");
            self.kv_config.dtype = KvDtype::Q8;
        }
        llm_kernel::weight_view::release_device_memory(&self.device)?;
        Ok(())
    }

    fn drop_kv_pools(&self) {
        self.paged_kv_pools.lock().clear();
        self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// Runs fixed token ids with exact and then `compressed` pages; returns the mean
    /// divergence of the next-token predictions.
    fn probe_pages(&mut self, compressed: KvDtype) -> Result<f32> {
        const SEQS: usize = 8;
        const LEN: usize = 64;
        const PAGES: usize = LEN / llm_kernel::flash_paged::PAGED_BLOCK_SIZE;
        let vocab = self.meta.as_ref().ok_or_else(|| anyhow!("KV probe: no model loaded"))?.vocab_size;
        let (lo, hi) = if vocab > 200 { (100, vocab.min(50_000)) } else { (0, vocab.max(1)) };
        let mut state = 0x2545_F491u32;
        let token_ids = (0..SEQS * LEN)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                lo as u32 + state % (hi - lo) as u32
            })
            .collect();
        let seq_ids: Vec<SeqId> = (0..SEQS as u64).map(|i| SeqId::MAX - i).collect();
        let batch = BatchInput {
            seq_ids: seq_ids.clone(),
            token_ids,
            cu_seqlens: (0..=SEQS as u32).map(|i| i * LEN as u32).collect(),
            block_tables: (0..SEQS).map(|i| (0..PAGES).map(|p| (i * PAGES + p) as BlockId).collect()).collect(),
            is_prefill: vec![true; SEQS],
            media: Vec::new(),
            need_logits: Vec::new(),
            sampling: Vec::new(),
            penalty_tokens: Vec::new(),
            guesses: Vec::new(),
            adapters: Vec::new(),
        };
        let mut log_probs = Vec::with_capacity(2);
        for dtype in [KvDtype::F16, compressed] {
            self.kv_config.dtype = dtype;
            self.key_centers.lock().measuring = dtype == KvDtype::F16;
            self.drop_kv_pools();
            let out = self.run_step(&batch);
            for &s in &seq_ids {
                crate::backend::LlmBackend::clear_sequence(self, s);
            }
            // Whatever happened, the configured format stays what it was.
            self.kv_config.dtype = compressed;
            let rows = out?.logits.ok_or_else(|| anyhow!("KV probe: the model returned no logits"))?;
            let width = rows.first().map_or(0, Vec::len);
            let t = Tensor::from_vec(rows.concat(), (SEQS, width), &Device::Cpu)?;
            log_probs.push(candle_nn::ops::log_softmax(&t, D::Minus1)?);
        }
        let (exact, got) = (&log_probs[0], &log_probs[1]);
        Ok((exact.exp()? * (exact - got)?)?.sum(D::Minus1)?.mean_all()?.to_scalar::<f32>()?)
    }
}
