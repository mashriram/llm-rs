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
        // that needs smaller pages decides for all.
        let allowed: Vec<KvDtype> = [KvDtype::F16, KvDtype::Q8, KvDtype::Q4]
            .into_iter()
            .filter(|&d| d == KvDtype::F16 || (half_ok && flash_paged::paged_eligible(d, &self.device, head_dims.iter().copied())))
            .collect();
        let mut auto = auto_kv_dtype(&self.device, meta, &kv_layers, self.device_share, &allowed);
        if let Some(tp) = &self.tp {
            let mut votes = [(auto != KvDtype::F16) as u8 as f32, (auto == KvDtype::Q4) as u8 as f32];
            tp.all_reduce_sum(&mut votes)?;
            auto = match votes {
                [_, q4] if q4 > 0.0 => KvDtype::Q4,
                [q8, _] if q8 > 0.0 => KvDtype::Q8,
                _ => KvDtype::F16,
            };
        }
        let kv_dtype = match std::env::var("LLM_KV_DTYPE").as_deref() {
            Ok("q8") | Ok("Q8") => KvDtype::Q8,
            Ok("q4") | Ok("Q4") => KvDtype::Q4,
            Ok("f16") | Ok("F16") | Ok("bf16") | Ok("BF16") => KvDtype::F16,
            // Default `auto`: compressed pages when the F16 cache would not fit.
            _ => auto,
        };
        // The pool's kernels have no softcap.
        self.use_paged_kv = half_ok && self.attn_softcap.is_none() && flash_paged::paged_eligible(kv_dtype, &self.device, head_dims.iter().copied());
        if matches!(kv_dtype, KvDtype::Q8 | KvDtype::Q4) && !self.use_paged_kv && !self.device.is_cpu() {
            tracing::info!("{kv_dtype:?} KV requested without paged KV support on this device; using the block-store path");
        }
        self.kv_layers = kv_layers;
        self.paged_kv_pools.lock().clear();
        *self.key_centers.lock() = super::super::kv_center::KeyCenters::new(graph, meta, self.rope_dim);
        self.paged_kv_pool_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.decode_graphs.lock().clear();
        if self.use_paged_kv {
            println!(
                "  [kv] paged KV cache: {}-token pages, {} pages, {} attention layers",
                flash_paged::PAGED_BLOCK_SIZE,
                match kv_dtype {
                    KvDtype::Q8 => "int8",
                    KvDtype::Q4 => "4-bit",
                    _ => "F16/BF16",
                },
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
