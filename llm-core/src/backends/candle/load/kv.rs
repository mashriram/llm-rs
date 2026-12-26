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
        let allowed: Vec<KvDtype> = [KvDtype::F16, KvDtype::Q8, KvDtype::Q4]
            .into_iter()
            // What token masks keep beside K and V is stored as it is.
            .filter(|&d| d == KvDtype::F16 || (self.token_masks.is_empty() && half_ok && flash_paged::paged_eligible(d, &self.device, head_dims.iter().copied())))
            .collect();
        let auto = auto_kv_dtype(&self.device, meta, &kv_layers, self.device_share, &allowed);
        let chosen = match std::env::var("LLM_KV_DTYPE").as_deref() {
            Ok("q8") | Ok("Q8") => Some(KvDtype::Q8),
            Ok("q4") | Ok("Q4") => Some(KvDtype::Q4),
            Ok("f16") | Ok("F16") | Ok("bf16") | Ok("BF16") => Some(KvDtype::F16),
            // Default `auto`: compressed pages when the F16 cache would not fit.
            _ => None,
        };
        let tp = self.tp.as_deref();
        let kv_dtype = agreed_dtype(tp, chosen, auto)?;
        if !self.token_masks.is_empty() && kv_dtype != KvDtype::F16 {
            anyhow::bail!("this model picks what its tokens attend to by content, which needs an uncompressed KV cache: use the f16 format");
        }
        // Pages and the block store cut the context into blocks of different
        // sizes, and rank 0 hands out the blocks for all.
        let pages = half_ok && !self.has_special_scores(meta);
        self.use_paged_kv =
            on_every_rank(tp, pages && flash_paged::paged_eligible(kv_dtype, &self.device, head_dims.iter().copied()))?;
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

/// The KV format of all ranks. They measure free memory separately but must
/// store KV alike: a format asked for on any rank counts for all, else the
/// narrowest that one of them needs.
fn agreed_dtype(tp: Option<&dyn crate::tp::Collective>, chosen: Option<KvDtype>, auto: KvDtype) -> Result<KvDtype> {
    let Some(tp) = tp else { return Ok(chosen.unwrap_or(auto)) };
    const FORMATS: [KvDtype; 3] = [KvDtype::Q4, KvDtype::Q8, KvDtype::F16];
    let mut votes = [0f32; 6];
    for (i, f) in FORMATS.into_iter().enumerate() {
        votes[i] = (chosen == Some(f)) as u8 as f32;
        votes[3 + i] = (auto == f) as u8 as f32;
    }
    tp.all_reduce_sum(&mut votes)?;
    let named = |v: &[f32]| FORMATS.into_iter().zip(v.to_vec()).filter(|(_, n)| *n > 0.0).map(|(f, _)| f).collect::<Vec<_>>();
    match named(&votes[..3])[..] {
        [] => Ok(named(&votes[3..]).first().copied().unwrap_or(auto)),
        [one] => Ok(one),
        ref several => Err(anyhow!("tensor parallel: the ranks were started with different --kv-cache formats: {several:?}")),
    }
}

/// Whether `yes` holds on every rank.
fn on_every_rank(tp: Option<&dyn crate::tp::Collective>, yes: bool) -> Result<bool> {
    let Some(tp) = tp else { return Ok(yes) };
    let mut no = [!yes as u8 as f32];
    tp.all_reduce_sum(&mut no)?;
    Ok(no[0] == 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on_two_ranks<T: Send + 'static>(f: impl Fn(&dyn crate::tp::Collective) -> T + Send + Clone + 'static) -> Result<Vec<T>> {
        let group = crate::tp::LocalGroup::new(2);
        let ranks: Vec<_> = (0..2)
            .map(|r| {
                let (member, f) = (group.member(r), f.clone());
                std::thread::spawn(move || f(member.as_ref()))
            })
            .collect();
        ranks.into_iter().map(|h| h.join().map_err(|_| anyhow!("rank panicked"))).collect()
    }

    /// A rank that stored KV differently would run other reductions than the rest.
    #[test]
    fn ranks_agree_on_how_kv_is_stored() -> Result<()> {
        use KvDtype::{F16, Q4, Q8};
        let agree = |chosen: [Option<KvDtype>; 2], auto: [KvDtype; 2]| -> Result<Vec<Option<KvDtype>>> {
            on_two_ranks(move |tp| agreed_dtype(Some(tp), chosen[tp.rank()], auto[tp.rank()]).ok())
        };
        assert_eq!(agree([Some(Q4), None], [F16, F16])?, [Some(Q4); 2]); // --kv-cache on rank 0 only
        assert_eq!(agree([None, Some(F16)], [Q4, F16])?, [Some(F16); 2]);
        assert_eq!(agree([None, None], [Q8, F16])?, [Some(Q8); 2]);
        assert_eq!(agree([None, None], [Q8, Q4])?, [Some(Q4); 2]);
        assert_eq!(agree([Some(Q4), Some(F16)], [F16, F16])?, [None; 2]);
        // One rank without pages (a CPU beside a GPU): none uses them.
        assert_eq!(on_two_ranks(|tp| on_every_rank(Some(tp), tp.rank() == 0).ok())?, [Some(false); 2]);
        assert_eq!(on_two_ranks(|tp| on_every_rank(Some(tp), true).ok())?, [Some(true); 2]);
        Ok(())
    }
}
