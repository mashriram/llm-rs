//! KV-cache sizing: bytes per token, the int8-KV auto policy, and growth of
//! the paged KV pools used by captured decode.

use anyhow::Result;
use candle_core::Device;

use super::CandleBackend;
use crate::backends::flash_paged;
use crate::types::*;

/// KV bytes per cached token across `kv_layers` at `elem_bytes` per value,
/// plus `extra` bytes per (layer, kv head) (int8 scales).
pub(super) fn kv_bytes_per_token(meta: &ModelMeta, kv_layers: &[usize], elem_bytes: usize, extra: usize) -> usize {
    kv_layers
        .iter()
        .map(|&l| 2 * meta.n_kv_heads * (meta.get_head_dim(l) * elem_bytes + extra))
        .sum()
}

/// `LLM_KV_DTYPE=auto` policy: int8 pages when the F16 cache for the target
/// token budget (`LLM_KV_TARGET_TOKENS`, default 32768 = the default serving
/// block pool) does not fit in free device memory after weights minus the
/// activation reserve (`LLM_VRAM_RESERVE_MB`, default 1024). Decided once at
/// load from measured free memory - no per-model rules.
/// `share`: ranks splitting this device (each gets `1/share` of it).
pub(super) fn auto_kv_wants_q8(device: &Device, meta: &ModelMeta, kv_layers: &[usize], share: usize) -> bool {
    if kv_layers.is_empty() {
        return false;
    }
    let Some(free) = crate::profile::device_free_bytes(device) else {
        return false;
    };
    let free = free / share.max(1) as u64;
    let reserve = std::env::var("LLM_VRAM_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mb| mb << 20)
        .unwrap_or(1 << 30);
    let target = std::env::var("LLM_KV_TARGET_TOKENS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(32768);
    let f16 = kv_bytes_per_token(meta, kv_layers, 2, 0) as u64 * target;
    let q8 = kv_bytes_per_token(meta, kv_layers, 1, 4) as u64 * target;
    let avail = free.saturating_sub(reserve);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if f16 > avail {
        println!(
            "  [kv] auto: F16 KV for {target} tokens needs {:.2} GiB, {:.2} GiB available -> int8 KV ({:.2} GiB)",
            gib(f16),
            gib(avail),
            gib(q8)
        );
        true
    } else {
        false
    }
}

impl CandleBackend {
    pub(super) fn ensure_paged_kv_pools(&self, meta: &ModelMeta, need_blocks: usize) -> Result<u64> {
        let mut pools = self.paged_kv_pools.lock();
        let mut grew = false;
        let q8 = self.kv_config.dtype == KvDtype::Q8;
        for &layer_idx in &self.kv_layers {
            let cur = pools.get(&layer_idx).map(|p| p.blocks()).transpose()?.unwrap_or(0);
            if cur < need_blocks {
                if !grew && cur > 0 {
                    // Queued work (a launched CUDA graph) may still read the
                    // pools about to be replaced: wait for it before freeing.
                    self.device.synchronize()?;
                }
                let cap = need_blocks.next_power_of_two().max(256);
                let head_dim = meta.get_head_dim(layer_idx);
                let pool = flash_paged::PagedPool::zeros(cap, meta.n_kv_heads, head_dim, self.compute_dtype, q8, &self.device)?;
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
