//! KV-cache configuration at load: which layers own a cache, KV dtype
//! (auto int8 under memory pressure), paged vs host-managed layout.

use super::super::*;

impl CandleBackend {
    /// Configures the KV cache for `graph` and returns its (empty) sequence table.
    pub(super) fn configure_kv(&mut self, graph: &ComputeGraph, meta: &ModelMeta) -> Result<RawKvCache> {
        let kv_cache = RawKvCache::new();

        // KV pools exist only for layers whose attention owns a cache.
        let mut kv_layers: Vec<usize> = graph
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::PagedAttention { layer_idx, .. } => Some(if meta.is_kv_shared(*layer_idx) {
                    meta.get_kv_source_layer(*layer_idx)
                } else {
                    *layer_idx
                }),
                _ => None,
            })
            .collect();
        kv_layers.sort_unstable();
        kv_layers.dedup();
        let head_dims: Vec<usize> = kv_layers.iter().map(|&l| meta.get_head_dim(l)).collect();
        let half_ok = matches!(self.compute_dtype, DType::F16 | DType::BF16);
        // Tensor parallel: every rank waits here until all have placed their
        // weights, so free memory measured below is what is left for KV on a
        // shared device. Unconditional, so every rank takes part.
        if let Some(tp) = &self.tp {
            tp.all_reduce_sum(&mut [0.0])?;
        }
        // Ranks measure free memory separately but must store KV alike: one
        // that needs int8 pages decides for all.
        let q8_ok = half_ok && flash_paged::paged_eligible(KvDtype::Q8, &self.device, head_dims.iter().copied());
        let mut wants_q8 = q8_ok && auto_kv_wants_q8(&self.device, &meta, &kv_layers, self.device_share);
        if let Some(tp) = &self.tp {
            let mut votes = [wants_q8 as u8 as f32];
            tp.all_reduce_sum(&mut votes)?;
            wants_q8 = votes[0] > 0.0;
        }
        let kv_dtype = match std::env::var("LLM_KV_DTYPE").as_deref() {
            Ok("q8") | Ok("Q8") => KvDtype::Q8,
            Ok("q4") | Ok("Q4") => KvDtype::Q4,
            Ok("f16") | Ok("F16") | Ok("bf16") | Ok("BF16") => KvDtype::F16,
            // Default `auto`: int8 pages when the F16 cache would not fit.
            _ if wants_q8 => KvDtype::Q8,
            _ => KvDtype::F16,
        };
        self.use_paged_kv = half_ok && flash_paged::paged_eligible(kv_dtype, &self.device, head_dims.iter().copied());
        if kv_dtype == KvDtype::Q8 && !self.use_paged_kv && !self.device.is_cpu() {
            tracing::info!("int8 KV requested without paged KV support on this device; using the block-store Q8 path");
        }
        self.kv_layers = kv_layers;
        self.paged_kv_pools.lock().clear();
        self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.decode_graphs.lock().clear();
        if self.use_paged_kv {
            println!(
                "  [kv] paged KV cache: {}-token pages, {} pages, {} attention layers",
                flash_paged::PAGED_BLOCK_SIZE,
                if kv_dtype == KvDtype::Q8 { "int8" } else { "F16/BF16" },
                self.kv_layers.len()
            );
        }
        self.kv_config = KvCacheConfig {
            n_layers: meta.n_layers,
            n_kv_heads: meta.n_kv_heads,
            head_dim: meta.head_dim,
            block_size: if self.use_paged_kv { flash_paged::PAGED_BLOCK_SIZE } else { 16 },
            dtype: kv_dtype,
        };

        Ok(kv_cache)
    }
}
