//! Run-time fine-tuning adapters (see `crate::adapter`): loading against
//! this model's layers, and applying them to the rows of the sequences that
//! selected them.

use super::*;
use crate::adapter::{Adapter, AdapterId};
use std::sync::Arc;

/// The rows of one forward step that use one adapter.
pub(super) struct StepAdapter {
    pub adapter: Arc<Adapter>,
    /// Token rows (prefill + decode), on the step device.
    pub token_rows: Tensor,
    /// Sequence rows (outputs reduced to one row per sequence: lm_head).
    pub seq_rows: Tensor,
    pub all_tokens: bool,
    pub all_seqs: bool,
}

impl CandleBackend {
    /// Groups the batch's sequences by adapter.
    pub(super) fn step_adapters(&self, batch: &BatchInput, dev: &Device) -> Result<Vec<StepAdapter>> {
        if batch.adapters.iter().all(Option::is_none) {
            return Ok(Vec::new());
        }
        let loaded = self.adapters.read();
        let mut groups: Vec<(AdapterId, Vec<u32>, Vec<u32>)> = Vec::new();
        for (i, a) in batch.adapters.iter().enumerate() {
            let Some(id) = a else { continue };
            let gi = match groups.iter().position(|g| g.0 == *id) {
                Some(g) => g,
                None => {
                    groups.push((*id, Vec::new(), Vec::new()));
                    groups.len() - 1
                }
            };
            let (s, e) = (batch.cu_seqlens[i], batch.cu_seqlens[i + 1]);
            groups[gi].1.extend(s..e);
            groups[gi].2.push(i as u32);
        }
        let total = batch.token_ids.len();
        let n = batch.seq_ids.len();
        groups
            .into_iter()
            .map(|(id, tok, seq)| {
                let adapter = loaded.get(&id).cloned().ok_or_else(|| anyhow!("adapter {id} is not loaded"))?;
                Ok(StepAdapter {
                    adapter,
                    all_tokens: tok.len() == total,
                    all_seqs: seq.len() == n,
                    token_rows: Tensor::from_vec(tok.clone(), tok.len(), dev)?,
                    seq_rows: Tensor::from_vec(seq.clone(), seq.len(), dev)?,
                })
            })
            .collect()
    }

    /// Rows of a `[.., rows, features]` activation that belong to `sa`.
    fn rows_for<'a>(sa: &'a StepAdapter, rows: usize, total: usize, n_seqs: usize) -> Result<(&'a Tensor, bool)> {
        if rows == total {
            Ok((&sa.token_rows, sa.all_tokens))
        } else if rows == n_seqs {
            Ok((&sa.seq_rows, sa.all_seqs))
        } else {
            Err(anyhow!("adapter: activation has {rows} rows; batch has {total} tokens / {n_seqs} sequences"))
        }
    }

    /// IA³ feed-forward: scale the input rows of adapted sequences.
    pub(super) fn adapter_prescale(&self, step: &[StepAdapter], weight: &str, x: Tensor, total: usize, n_seqs: usize) -> Result<Tensor> {
        let mut x = x;
        for sa in step {
            let Some(s) = sa.adapter.linear.get(weight).and_then(|l| l.in_scale.as_ref()) else { continue };
            let dims = x.dims().to_vec();
            let k = *dims.last().ok_or_else(|| anyhow!("adapter: scalar input"))?;
            let flat = x.reshape(((), k))?;
            let (rows, all) = Self::rows_for(sa, flat.dim(0)?, total, n_seqs)?;
            let dt = flat.dtype();
            let scaled = if all {
                flat.to_dtype(DType::F32)?.broadcast_mul(s)?.to_dtype(dt)?
            } else {
                let sel = flat.index_select(rows, 0)?.to_dtype(DType::F32)?;
                let upd = (sel.broadcast_mul(s)? - &sel)?.to_dtype(dt)?;
                flat.index_add(rows, &upd, 0)?
            };
            x = scaled.reshape(dims)?;
        }
        Ok(x)
    }

    /// Replaces the adapted rows of a linear layer's output (bias included).
    pub(super) fn adapter_linear(
        &self,
        step: &[StepAdapter],
        weight: &str,
        x: &Tensor,
        out: Tensor,
        bias: Option<&Tensor>,
        total: usize,
        n_seqs: usize,
    ) -> Result<Tensor> {
        let mut out = out;
        for sa in step {
            let Some(la) = sa.adapter.linear.get(weight) else { continue };
            let dims = out.dims().to_vec();
            let n_out = *dims.last().ok_or_else(|| anyhow!("adapter: scalar output"))?;
            let k = *x.dims().last().ok_or_else(|| anyhow!("adapter: scalar input"))?;
            let xf = x.reshape(((), k))?;
            let of = out.reshape(((), n_out))?;
            let (rows, all) = Self::rows_for(sa, of.dim(0)?, total, n_seqs)?;
            let dt = of.dtype();
            let (x_r, o_r) = if all {
                (xf.to_dtype(DType::F32)?, of.to_dtype(DType::F32)?)
            } else {
                (xf.index_select(rows, 0)?.to_dtype(DType::F32)?, of.index_select(rows, 0)?.to_dtype(DType::F32)?)
            };
            let bias32 = bias.map(|b| b.to_dtype(DType::F32)).transpose()?;
            let base = match &bias32 {
                Some(b) => o_r.broadcast_sub(b)?,
                None => o_r.clone(),
            };
            let y = la.apply(&x_r, &base, bias32.as_ref())?;
            let new = if all { y.to_dtype(dt)? } else { of.index_add(rows, &(y - o_r)?.to_dtype(dt)?, 0)? };
            out = new.reshape(dims)?;
        }
        Ok(out)
    }

    /// Embedding-layer adapters for the token rows of adapted sequences.
    pub(super) fn adapter_embed(&self, step: &[StepAdapter], weight: &str, ids: &Tensor, out: Tensor) -> Result<Tensor> {
        let mut out = out;
        for sa in step {
            let Some(ea) = sa.adapter.embed.get(weight) else { continue };
            let dims = out.dims().to_vec();
            let h = *dims.last().ok_or_else(|| anyhow!("adapter: scalar embedding"))?;
            let of = out.reshape(((), h))?;
            let idf = ids.flatten_all()?.to_device(of.device())?;
            if of.dim(0)? != idf.dim(0)? {
                return Err(anyhow!("adapter: embedding output rows do not match the token ids"));
            }
            let rows = &sa.token_rows;
            let dt = of.dtype();
            let new = if sa.all_tokens {
                ea.apply(&idf, &of.to_dtype(DType::F32)?)?.to_dtype(dt)?
            } else {
                let base = of.index_select(rows, 0)?.to_dtype(DType::F32)?;
                let y = ea.apply(&idf.index_select(rows, 0)?, &base)?;
                of.index_add(rows, &(y - base)?.to_dtype(dt)?, 0)?
            };
            out = new.reshape(dims)?;
        }
        Ok(out)
    }

    /// `(out, in)` of a linear layer's weight as loaded on this rank.
    fn weight_out_in(&self, name: &str) -> Result<(usize, usize)> {
        if let Some(q) = self.quantized_weights.get(name) {
            return Ok(q.shape().dims2()?);
        }
        if let Some(t) = self.host_tables.get(name) {
            return Ok(t.dims());
        }
        if let Some(t) = self.weights.get(name) {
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
        } else if let Some(t) = self.weights.get(name) {
            if self.pretransposed_matmul_weights.contains(name) { t.t()?.contiguous()? } else { t.clone() }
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
        let adapter = Adapter { method: adapter.method, linear, embed, base_copies: HashMap::new() };
        self.adapters.write().insert(id, Arc::new(adapter));
        println!("  [adapter] {id}: {method} on {n} layer(s) from {}", path.display());
        Ok(())
    }

    pub(super) fn unload_adapter_impl(&self, id: AdapterId) {
        self.adapters.write().remove(&id);
    }
}
