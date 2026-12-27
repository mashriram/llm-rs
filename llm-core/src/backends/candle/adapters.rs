//! Run-time fine-tuning adapters (see `crate::adapter`): loading against
//! this model's layers, and applying them to the rows of the sequences that
//! selected them.

use super::*;
use crate::adapter::{Adapter, AdapterId, AdapterMix, RowOrder};
use candle_core::D;
use std::sync::Arc;

/// Which rows of an activation an adapter changes, and how strongly.
pub(super) struct Rows {
    index: Tensor,
    /// Every row, so nothing has to be selected.
    all: bool,
    /// `[rows, 1]`; `None` = 1 everywhere.
    weights: Option<Tensor>,
    /// No row of this step has a second adapter or a weight other than 1.
    plain: bool,
}

impl Rows {
    fn new(rows: Vec<(u32, f32)>, total: usize, plain: bool, dev: &Device) -> Result<Self> {
        let n = rows.len();
        let (index, weights): (Vec<u32>, Vec<f32>) = rows.into_iter().unzip();
        let weights = if weights.iter().all(|&w| w == 1.0) { None } else { Some(Tensor::from_vec(weights, (n, 1), dev)?) };
        Ok(Self { index: Tensor::from_vec(index, n, dev)?, all: n == total, weights, plain })
    }

    /// This adapter's rows of `t`, as F32.
    fn of(&self, t: &Tensor) -> Result<Tensor> {
        let t = if self.all { t.clone() } else { t.index_select(&self.index, 0)? };
        Ok(t.to_dtype(DType::F32)?)
    }

    /// Adds the weighted change from `before` to `after` (this adapter's rows,
    /// F32) to `out`, which may already hold the changes of other adapters.
    fn add_change(&self, out: Tensor, before: &Tensor, after: Tensor) -> Result<Tensor> {
        let dt = out.dtype();
        if self.all && self.plain {
            return Ok(after.to_dtype(dt)?);
        }
        let mut change = (after - before)?;
        if let Some(w) = &self.weights {
            change = change.broadcast_mul(w)?;
        }
        let change = change.to_dtype(dt)?;
        Ok(if self.all { (out + change)? } else { out.index_add(&self.index, &change, 0)? })
    }
}

/// The rows of one forward step that use one adapter.
pub(super) struct StepAdapter {
    pub adapter: Arc<Adapter>,
    /// Token rows (prefill + decode), on the step device.
    pub tokens: Rows,
    /// Rows of the output (what is reduced to them: lm_head).
    pub seqs: Rows,
}

impl CandleBackend {
    /// Groups the batch's sequences by adapter.
    pub(super) fn step_adapters(&self, batch: &BatchInput, dev: &Device) -> Result<Vec<StepAdapter>> {
        if batch.adapters.iter().all(AdapterMix::is_empty) {
            return Ok(Vec::new());
        }
        type Weighted = Vec<(u32, f32)>;
        let outputs = batch.output_rows();
        let mut groups: std::collections::BTreeMap<AdapterId, (Weighted, Weighted)> = Default::default();
        for (i, mix) in batch.adapters.iter().enumerate() {
            for &(id, w) in mix.parts() {
                let (tokens, seqs) = groups.entry(id).or_default();
                tokens.extend((batch.cu_seqlens[i]..batch.cu_seqlens[i + 1]).map(|t| (t, w)));
                seqs.extend((0..).zip(&outputs).filter(|(_, o)| o.0 == i).map(|(row, _)| (row, w)));
            }
        }
        let plain = batch.adapters.iter().all(AdapterMix::is_plain);
        let loaded = self.adapters.read();
        groups
            .into_iter()
            .map(|(id, (tokens, seqs))| {
                Ok(StepAdapter {
                    adapter: loaded.get(&id).cloned().ok_or_else(|| anyhow!("adapter {id} is not loaded"))?,
                    tokens: Rows::new(tokens, batch.token_ids.len(), plain, dev)?,
                    seqs: Rows::new(seqs, outputs.len(), plain, dev)?,
                })
            })
            .collect()
    }

    /// Rows of a `[.., rows, features]` activation that belong to `sa`.
    fn rows_for(sa: &StepAdapter, rows: usize, total: usize, n_outputs: usize) -> Result<&Rows> {
        if rows == total {
            Ok(&sa.tokens)
        } else if rows == n_outputs {
            Ok(&sa.seqs)
        } else {
            Err(anyhow!("adapter: activation has {rows} rows; batch has {total} tokens / {n_outputs} output rows"))
        }
    }

    /// IA³ feed-forward: the input the base weight gets for adapted rows. The
    /// layer is linear, so weighted input changes are weighted output changes.
    pub(super) fn adapter_prescale(&self, step: &[StepAdapter], weight: &str, x: &Tensor, total: usize, n_outputs: usize) -> Result<Tensor> {
        let mut out = x.clone();
        for sa in step {
            let Some(s) = sa.adapter.linear.get(weight).and_then(|l| l.in_scale.as_ref()) else { continue };
            let flat = x.flatten_to(D::Minus2)?;
            let rows = Self::rows_for(sa, flat.dim(0)?, total, n_outputs)?;
            let before = rows.of(&flat)?;
            let after = before.broadcast_mul(s)?;
            out = rows.add_change(out.reshape(flat.dims())?, &before, after)?.reshape(x.dims())?;
        }
        Ok(out)
    }

    /// Whether one sequence may both scale this layer's input and change its
    /// output.
    pub(super) fn needs_unscaled(step: &[StepAdapter], weight: &str) -> bool {
        let any = |scales: bool| step.iter().any(|sa| !sa.tokens.plain && sa.adapter.linear.get(weight).is_some_and(|l| l.in_scale.is_some() == scales));
        any(true) && any(false)
    }

    /// Adds every adapter's change to a linear layer's output `out`. `x` is the
    /// layer's input before [`Self::adapter_prescale`] and `base` the base
    /// layer's output for it, bias included.
    pub(super) fn adapter_linear(
        &self,
        step: &[StepAdapter],
        weight: &str,
        x: &Tensor,
        base: &Tensor,
        out: Tensor,
        bias: Option<&Tensor>,
        total: usize,
        n_outputs: usize,
    ) -> Result<Tensor> {
        let adapted = |sa: &&StepAdapter| sa.adapter.linear.get(weight).is_some_and(|l| l.in_scale.is_none());
        if !step.iter().any(|sa| adapted(&sa)) {
            return Ok(out);
        }
        let dims = out.dims().to_vec();
        let (xf, base) = (x.flatten_to(D::Minus2)?, base.flatten_to(D::Minus2)?);
        let bias = bias.map(|b| b.to_dtype(DType::F32)).transpose()?;
        let mut out = out.flatten_to(D::Minus2)?;
        for sa in step.iter().filter(adapted) {
            let Some(la) = sa.adapter.linear.get(weight) else { continue };
            let rows = Self::rows_for(sa, base.dim(0)?, total, n_outputs)?;
            let before = rows.of(&base)?;
            let no_bias = match &bias {
                Some(b) => before.broadcast_sub(b)?,
                None => before.clone(),
            };
            let after = la.apply(&rows.of(&xf)?, &no_bias, bias.as_ref())?;
            out = rows.add_change(out, &before, after)?;
        }
        Ok(out.reshape(dims)?)
    }

    /// Embedding-layer adapters for the token rows of adapted sequences.
    pub(super) fn adapter_embed(&self, step: &[StepAdapter], weight: &str, ids: &Tensor, out: Tensor) -> Result<Tensor> {
        if !step.iter().any(|sa| sa.adapter.embed.contains_key(weight)) {
            return Ok(out);
        }
        let dims = out.dims().to_vec();
        let base = out.flatten_to(D::Minus2)?;
        let ids = ids.flatten_all()?.to_device(base.device())?;
        if base.dim(0)? != ids.dim(0)? {
            return Err(anyhow!("adapter: embedding output rows do not match the token ids"));
        }
        let mut out = base.clone();
        for sa in step {
            let Some(ea) = sa.adapter.embed.get(weight) else { continue };
            let before = sa.tokens.of(&base)?;
            let ids = if sa.tokens.all { ids.clone() } else { ids.index_select(&sa.tokens.index, 0)? };
            out = sa.tokens.add_change(out, &before, ea.apply(&ids, &before)?)?;
        }
        Ok(out.reshape(dims)?)
    }

    pub(super) fn check_adapters_impl(&self, mix: &AdapterMix) -> Result<()> {
        let loaded = self.adapters.read();
        match mix.parts().iter().find(|(id, _)| !loaded.contains_key(id)) {
            Some((id, _)) => Err(anyhow!("adapter {id} is not loaded")),
            None => Ok(()),
        }
    }

    /// A weight that is not in blocks: from safetensors, or an unquantized one
    /// of a GGUF file.
    fn dense_weight(&self, name: &str) -> Option<Tensor> {
        self.weights.get(name).cloned().or_else(|| self.deq_cache.lock().get(name).cloned())
    }

    /// `(out, in)` of a linear layer's weight as loaded on this rank.
    fn weight_out_in(&self, name: &str) -> Result<(usize, usize)> {
        if let Some(q) = self.quantized_weights.get(name) {
            return Ok(q.shape().dims2()?);
        }
        if let Some(t) = self.host_tables.get(name) {
            return Ok(t.dims());
        }
        if let Some(t) = self.dense_weight(name) {
            let (a, b) = t.dims2()?;
            return Ok(if self.pretransposed_matmul_weights.contains(name) { (b, a) } else { (a, b) });
        }
        if let Some(q) = self.qmatmul_cache.lock().get(name) {
            return Ok(match q {
                QMatMul::QTensor(q) => q.shape().dims2()?,
                QMatMul::Tensor(t) | QMatMul::TensorF16(t) => t.dims2()?,
            });
        }
        if let Some(w) = self.group_q4.get(name) {
            return Ok((w.out_features(), w.in_features()));
        }
        if let Some((n, k)) = self.vulkan.as_ref().and_then(|vk| vk.weight_shape(name)) {
            return Ok((n, k));
        }
        Err(anyhow!("adapter: base weight {name} not found"))
    }

    /// Base weight `[out, in]` as F32 on the host (DoRA norms).
    fn base_weight_f32(&self, name: &str) -> Result<Tensor> {
        let t = if let Some(q) = self.quantized_weights.get(name) {
            q.dequantize(&Device::Cpu)?
        } else if let Some(t) = self.host_tables.get(name) {
            t.to_qtensor()?.dequantize(&Device::Cpu)?
        } else if let Some(t) = self.dense_weight(name) {
            if self.pretransposed_matmul_weights.contains(name) { t.t()?.contiguous()? } else { t }
        } else if let Some(w) = self.group_q4.get(name) {
            w.dequantize()?
        } else if let Some(q) = self.qmatmul_cache.lock().get(name) {
            match q {
                QMatMul::QTensor(q) => q.dequantize(&Device::Cpu)?,
                QMatMul::Tensor(t) | QMatMul::TensorF16(t) => t.clone(),
            }
        } else {
            return Err(anyhow!("adapter: DoRA needs base weight {name}, which is not readable on this backend"));
        };
        Ok(t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?)
    }

    /// Loads an adapter and checks every adapted layer against the model.
    pub(super) fn load_adapter_impl(&self, id: AdapterId, path: &Path) -> Result<()> {
        let graph = self.graph.as_ref().ok_or_else(|| anyhow!("adapter: load the model first"))?;
        let mut adapter = crate::adapter::load(path)?;
        let mut linear_weights: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut embed_weights: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut lm_head: Option<&str> = None;
        for op in &graph.ops {
            match op {
                Operator::MatMul { weight, output, .. } => {
                    linear_weights.insert(weight);
                    if output == "logits" || output == "raw_logits" {
                        lm_head = Some(weight);
                    }
                }
                Operator::Embed { weight, .. } => {
                    embed_weights.insert(weight);
                }
                _ => {}
            }
        }
        // A tied model's lm_head is the embedding matrix under another name.
        if let (Some(la), Some(h)) = (adapter.linear.remove("lm_head.weight"), lm_head) {
            adapter.linear.insert(h.to_string(), la);
        }
        for (name, shape) in std::mem::take(&mut adapter.base_copies) {
            let name = match (name.as_str(), lm_head) {
                ("lm_head.weight", Some(h)) => h.to_string(),
                _ => name,
            };
            if name.ends_with(".bias") {
                continue;
            }
            let base = self.weight_out_in(&name).map_err(|_| {
                anyhow!("adapter: saved base layer {name} is not a weight of this model")
            })?;
            if shape != [base.0, base.1] {
                return Err(anyhow!(
                    "adapter: saved base layer {name} is {shape:?} but the model's is {base:?} (resized vocabulary); \
                     load the base model the adapter was trained with"
                ));
            }
            println!("  [adapter] {name}: saved base-layer copy has the model's shape; using the model's own weights");
        }
        let vera = adapter.method == "VERA";
        // GGUF files of some architectures order the rows of Q and K their own
        // way, and an adapter has the order of the model it was made for.
        let gguf_order = |reorders: bool| if reorders { RowOrder::Gguf } else { RowOrder::HuggingFace };
        let base_order = gguf_order(self.weights_from_gguf && self.arch.is_some_and(Arch::gguf_reorders_qk));
        let adapter_order = match &adapter.gguf_arch {
            Some(name) => gguf_order(Arch::of_gguf(name)?.gguf_reorders_qk()),
            None => RowOrder::HuggingFace,
        };
        let meta = self.meta.as_ref().ok_or_else(|| anyhow!("adapter: load the model first"))?;
        let heads = self.tp_plan.as_ref().map_or((meta.n_heads, meta.n_kv_heads), |p| (p.n_heads, p.n_kv_heads));
        let plan = self.tp_plan.as_ref();
        let mut linear = HashMap::new();
        // Sorted, so tensor-parallel ranks issue their load-time collectives
        // in the same order.
        let mut layers: Vec<(String, crate::adapter::LinearAdapter)> = std::mem::take(&mut adapter.linear).into_iter().collect();
        layers.sort_by(|a, b| a.0.cmp(&b.0));
        let all_reduce = |buf: &mut [f32]| -> Result<()> {
            self.tp
                .as_ref()
                .ok_or_else(|| anyhow!("adapter: tensor-parallel plan without a collective"))?
                .all_reduce_sum(buf)
        };
        for (name, mut la) in layers {
            // Fused layers have other names in GGUF files.
            let name = [("self_attn.qkv_proj.", "attn_qkv."), ("mlp.gate_up_proj.", "mlp.up_proj.")]
                .into_iter()
                .flat_map(|(a, b)| [(a, b), (b, a)])
                .map(|(a, b)| name.replace(a, b))
                .find(|n| !linear_weights.contains(name.as_str()) && linear_weights.contains(n.as_str()))
                .unwrap_or(name);
            if adapter_order != base_order {
                let n = if name.ends_with(".q_proj.weight") {
                    Some(heads.0)
                } else if name.ends_with(".k_proj.weight") {
                    Some(heads.1)
                } else {
                    None
                };
                if let Some(n) = n {
                    la.reorder_rows(n, base_order).with_context(|| name.clone())?;
                }
            }
            if !linear_weights.contains(name.as_str()) {
                return Err(anyhow!(
                    "adapter targets {name}, which is not a linear layer of this model (fused or renamed layers \
                     must be adapted under the base model's own names)"
                ));
            }
            let spec = plan.and_then(|p| p.spec(&name));
            let row_parallel = spec.is_some_and(|s| matches!(s.axis, crate::tp::Axis::In));
            // VeRA's shared A spans the widest targeted layer: cut it to this
            // layer's full input width before any tensor-parallel slicing.
            if vera {
                if let Some(lr) = la.low_rank.as_mut() {
                    let (_, local_in) = self.weight_out_in(&name)?;
                    let full_in = if row_parallel {
                        let mut v = [local_in as f32];
                        all_reduce(&mut v)?;
                        v[0].round() as usize
                    } else {
                        local_in
                    };
                    if lr.a.dim(1)? > full_in {
                        lr.a = lr.a.narrow(1, 0, full_in)?;
                    }
                }
            }
            // Tensor parallel: cut the adapter like its layer.
            if let (Some(plan), Some(_)) = (plan, spec) {
                let shard = |t: &Tensor, n: &str| -> Result<Tensor> {
                    plan.shard_dense(&name, t)?.ok_or_else(|| anyhow!("adapter: {n} of {name} has no shard"))
                };
                if let Some(lr) = la.low_rank.as_mut() {
                    if row_parallel {
                        lr.a = shard(&lr.a, "lora A")?;
                        if lr.b_bias.is_some() && plan.rank != 0 {
                            lr.b_bias = None;
                        }
                    } else {
                        lr.b = shard(&lr.b, "lora B")?;
                        if let Some(bb) = &lr.b_bias {
                            lr.b_bias = Some(shard(bb, "lora B bias")?);
                        }
                    }
                }
                if let Some(d) = &la.delta {
                    la.delta = Some(shard(d, "delta")?);
                }
                if let Some(w) = &la.replace {
                    la.replace = Some(shard(w, "replacement")?);
                }
                if let Some(b) = &la.replace_bias {
                    la.replace_bias = if row_parallel { (plan.rank == 0).then(|| b.clone()) } else { Some(shard(b, "replacement bias")?) };
                }
                if let Some(s) = &la.in_scale {
                    la.in_scale = Some(if row_parallel { shard(s, "input scale")? } else { s.clone() });
                }
                // Per-output-row scales are elementwise and linear, so on a
                // row-parallel layer each rank scales its full-width partial
                // sum (bias is rank 0's alone) and the all-reduce stays exact.
                if !row_parallel {
                    for (v, what) in [(&mut la.post_scale, "output scaling (IA3)"), (&mut la.dora_magnitude, "DoRA magnitude")] {
                        if let Some(t) = v.as_ref() {
                            *v = Some(shard(&t.flatten_all()?, what)?);
                        }
                    }
                }
            }
            let (n_out, n_in) = self.weight_out_in(&name)?;
            if let Some(lr) = la.low_rank.as_mut() {
                if lr.a.dim(1)? != n_in || lr.b.dim(0)? != n_out || lr.a.dim(0)? != lr.b.dim(1)? {
                    return Err(anyhow!(
                        "adapter: {name}: low-rank shapes A {:?} / B {:?} do not fit the layer ({n_out} x {n_in})",
                        lr.a.dims(),
                        lr.b.dims()
                    ));
                }
            }
            for (t, want, what) in [(&la.delta, (n_out, n_in), "delta"), (&la.replace, (n_out, n_in), "replacement")] {
                if let Some(t) = t {
                    if t.dims2()? != want {
                        return Err(anyhow!("adapter: {name}: {what} is {:?}, layer is {n_out} x {n_in}", t.dims()));
                    }
                }
            }
            for (t, want, what) in [
                (&la.in_scale, n_in, "input scale"),
                (&la.post_scale, n_out, "output scale"),
                (&la.dora_magnitude, n_out, "DoRA magnitude"),
            ] {
                if let Some(t) = t {
                    if t.elem_count() != want {
                        return Err(anyhow!("adapter: {name}: {what} has {} entries, layer needs {want}", t.elem_count()));
                    }
                }
            }
            if let Some(m) = la.dora_magnitude.take() {
                la.dora_magnitude = Some(m.flatten_all()?);
                if let Some(ss) = la.dora_row_sumsq(&self.base_weight_f32(&name)?)? {
                    // Row-parallel ranks hold a slice of each row: sum the
                    // squares across ranks for the full-row norm.
                    let ss = if row_parallel {
                        let mut v = ss.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                        all_reduce(&mut v)?;
                        Tensor::from_vec(v, ss.dims1()?, &Device::Cpu)?
                    } else {
                        ss
                    };
                    la.finish_dora(&ss.to_device(&Device::Cpu)?)?;
                }
            }
            if let Some(s) = la.post_scale.take() {
                la.post_scale = Some(s.flatten_all()?);
            }
            linear.insert(name, la.to_device(&self.device)?);
        }
        let mut embed = HashMap::new();
        for (name, ea) in std::mem::take(&mut adapter.embed) {
            if !embed_weights.contains(name.as_str()) {
                return Err(anyhow!("adapter targets embedding {name}, which this model does not have"));
            }
            let (vocab, hidden) = self.weight_out_in(&name)?;
            let bad = |what: &str, t: &Tensor, want: (usize, usize)| -> Result<()> {
                if t.dims2()? != want {
                    return Err(anyhow!("adapter: {name}: {what} is {:?}, embedding is {vocab} x {hidden}", t.dims()));
                }
                Ok(())
            };
            if let Some(t) = &ea.replace {
                bad("replacement", t, (vocab, hidden))?;
            }
            if let (Some(a), Some(b)) = (&ea.a_t, &ea.b) {
                let r = a.dim(1)?;
                bad("lora_embedding_A", a, (vocab, r))?;
                bad("lora_embedding_B", b, (hidden, r))?;
            }
            embed.insert(name, ea.to_device(&self.device)?);
        }
        let n = linear.len() + embed.len();
        let method = adapter.method.clone();
        let adapter = Adapter { method: adapter.method, linear, embed, ..Default::default() };
        self.adapters.write().insert(id, Arc::new(adapter));
        println!("  [adapter] {id}: {method} on {n} layer(s) from {}", path.display());
        Ok(())
    }

    pub(super) fn unload_adapter_impl(&self, id: AdapterId) {
        self.adapters.write().remove(&id);
    }
}
