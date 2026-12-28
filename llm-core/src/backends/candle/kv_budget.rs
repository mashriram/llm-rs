//! KV-cache sizing: bytes per token, the int8-KV auto policy, and growth of
//! the paged KV pools used by captured decode.

use anyhow::Result;
use candle_core::Device;

use super::CandleBackend;
use crate::backends::flash_paged;
use crate::types::*;

/// Bytes one cached token takes across `kv_layers` in paged storage.
pub(super) fn kv_bytes_per_token(meta: &ModelMeta, kv_layers: &[usize], dtype: KvDtype) -> usize {
    kv_layers
        .iter()
        .map(|&l| 2 * meta.get_n_kv_heads(l) * flash_paged::page_row_bytes(dtype, meta.get_head_dim(l)))
        .sum()
}

/// Context the user asked to make room for (`LLM_KV_TARGET_TOKENS`).
pub(super) fn requested_tokens() -> Option<usize> {
    std::env::var("LLM_KV_TARGET_TOKENS").ok()?.parse().ok().filter(|&t| t > 0)
}

/// Pages to allocate when a pool must hold `need`: doubling while small, then
/// in steps of 1024 (32k tokens), so a long context never reserves twice its size.
pub(super) fn grown_blocks(need: usize) -> usize {
    if need <= 1024 {
        need.next_power_of_two().max(256)
    } else {
        need.next_multiple_of(1024)
    }
}

/// `LLM_KV_DTYPE=auto` policy: the widest of `allowed` (widest first) whose
/// cache for the target token budget (`LLM_KV_TARGET_TOKENS`, default 32768 =
/// the default serving block pool) fits in free device memory after weights
/// minus the activation reserve (`LLM_VRAM_RESERVE_MB`, default 1024); the
/// narrowest if none does. Decided once at load from measured free memory -
/// no per-model rules.
/// `share`: ranks splitting this device (each gets `1/share` of it).
pub(super) fn auto_kv_dtype(device: &Device, meta: &ModelMeta, kv_layers: &[usize], share: usize, allowed: &[KvDtype]) -> KvDtype {
    if kv_layers.is_empty() {
        return KvDtype::F16;
    }
    let Some(free) = crate::profile::device_free_bytes(device) else {
        return KvDtype::F16;
    };
    let free = free / share.max(1) as u64;
    let reserve = std::env::var("LLM_VRAM_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mb| mb << 20)
        .unwrap_or(1 << 30);
    let target = requested_tokens().unwrap_or(32768) as u64;
    let avail = free.saturating_sub(reserve);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let bytes = |d| kv_bytes_per_token(meta, kv_layers, d) as u64 * target;
    let chosen = allowed.iter().copied().find(|&d| bytes(d) <= avail).or(allowed.last().copied()).unwrap_or(KvDtype::F16);
    if chosen != KvDtype::F16 {
        println!(
            "  [kv] auto: F16 KV for {target} tokens needs {:.2} GiB, {:.2} GiB available -> {chosen:?} KV ({:.2} GiB)",
            gib(bytes(KvDtype::F16)),
            gib(avail),
            gib(bytes(chosen))
        );
    }
    chosen
}

impl CandleBackend {
    /// Gives back what an ended request held. Candle frees Metal buffers only
    /// when it waits for the device, so an idle server would keep them.
    pub(super) fn free_unused_buffers(&self) {
        if !self.device.is_metal() {
            return;
        }
        if let Err(e) = self.device.synchronize() {
            tracing::warn!("unused GPU buffers were not freed: {e}");
        }
    }

    /// Allocates the whole cache now when a context size was asked for: one
    /// that does not fit fails here, not in the middle of a request, and the
    /// pools never have to grow (which briefly holds a layer twice).
    pub(super) fn reserve_requested_kv(&self, meta: &ModelMeta) -> Result<()> {
        let Some(tokens) = requested_tokens().filter(|_| self.use_paged_kv && !self.kv_layers.is_empty()) else {
            return Ok(());
        };
        let blocks = tokens.div_ceil(self.kv_config.block_size);
        let bytes = kv_bytes_per_token(meta, &self.kv_layers, self.kv_config.dtype) * blocks * self.kv_config.block_size;
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        self.ensure_paged_kv_pools(meta, blocks).map_err(|e| {
            let free = crate::profile::device_free_bytes(&self.device).unwrap_or(0) as usize;
            anyhow::anyhow!(
                "a {:?} KV cache for {tokens} tokens takes {:.2} GiB and does not fit this device ({:.2} GiB left): ask for a smaller context ({e})",
                self.kv_config.dtype,
                gib(bytes),
                gib(free)
            )
        })?;
        println!("  [kv] {:.2} GiB reserved for {tokens} tokens", gib(bytes));
        Ok(())
    }

    pub(super) fn ensure_paged_kv_pools(&self, meta: &ModelMeta, need_blocks: usize) -> Result<u64> {
        let mut pools = self.paged_kv_pools.lock();
        let mut grew = false;
        let cap = self.pool_blocks(need_blocks);
        self.grow_angles(cap)?;
        for &layer_idx in &self.kv_layers {
            let cur = pools.get(&layer_idx).map_or(0, |p| p.blocks());
            if cur < need_blocks {
                if !grew && cur > 0 {
                    // Queued work (a launched CUDA graph) may still read the
                    // pools about to be replaced: wait for it before freeing.
                    self.device.synchronize()?;
                }
                let head_dim = meta.get_head_dim(layer_idx);
                let pool = flash_paged::PagedPool::zeros(cap, meta.get_n_kv_heads(layer_idx), head_dim, self.compute_dtype, self.kv_config.dtype, &self.device)?;
                if let Some(old) = pools.get(&layer_idx) {
                    pool.copy_from(old)?;
                }
                pools.insert(layer_idx, pool);
                grew = true;
            }
        }
        drop(pools);
        if grew {
            let gen = self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            self.decode_graphs.lock().clear();
            Ok(gen)
        } else {
            Ok(self.paged_kv_pool_gen.load(std::sync::atomic::Ordering::SeqCst))
        }
    }
}
