//! Device-resident Vulkan execution: the whole decoder (norms, matmuls,
//! RoPE, paged attention over a device KV cache, gated MLP, logits) runs as
//! one program with one submit per step. Only the token embedding lookup is
//! done on the host. Decided once at load from the graph's op structure; a
//! graph with any op the program cannot express keeps the per-op path, with
//! the reason logged.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Device, Tensor};
use llm_kernel::vulkan::resident::{DeviceOp, DeviceProgram, GateKind, ProgramSpec, Rows, StepInput, Value};

use super::{CandleBackend, QMatMul};
use crate::graph::Operator;
use crate::types::{BatchInput, HiddenAct};

/// The compiled program plus what the host does before it (embedding).
pub(super) struct Resident {
    program: DeviceProgram,
    embed_weight: String,
    hidden: usize,
    vocab: usize,
}

/// Builds a [`ProgramSpec`] from graph ops, renaming each graph tensor name
/// to a fresh value on every write.
struct Compiler<'a> {
    be: &'a CandleBackend,
    values: Vec<Value>,
    names: HashMap<String, usize>,
    ops: Vec<DeviceOp>,
    vectors: HashMap<String, Vec<f32>>,
    rope_tables: Vec<Vec<f32>>,
    rope_keys: HashMap<(usize, u32), usize>,
    weights: HashMap<String, Tensor>,
}

impl Compiler<'_> {
    fn new_value(&mut self, name: &str, width: usize, rows: Rows) -> usize {
        self.values.push(Value { width, rows });
        let id = self.values.len() - 1;
        self.names.insert(name.to_string(), id);
        id
    }

    fn get(&self, name: &str) -> Result<usize> {
        self.names.get(name).copied().ok_or_else(|| anyhow!("reads `{name}`, which no device op produces"))
    }

    fn width(&self, v: usize) -> usize {
        self.values[v].width
    }

    fn vector(&mut self, name: &str) -> Result<usize> {
        if let Some(v) = self.vectors.get(name) {
            return Ok(v.len());
        }
        let t = self.be.get_weight(name, &mut self.weights)?;
        let v: Vec<f32> = t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let n = v.len();
        self.vectors.insert(name.to_string(), v);
        Ok(n)
    }

    fn rope_table(&mut self, rot_dim: usize, theta: f32) -> Result<usize> {
        let key = (rot_dim, theta.to_bits());
        if let Some(&i) = self.rope_keys.get(&key) {
            return Ok(i);
        }
        if self.be.rope_amplitude(&key).is_some() {
            bail!("the device program has no rotation with an amplitude");
        }
        let inv: Vec<f32> = self.be.get_inv_freq(rot_dim, theta, &Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        if inv.len() * 2 != rot_dim {
            return Err(anyhow!("RoPE table for dim {rot_dim} has {} frequencies", inv.len()));
        }
        self.rope_tables.push(inv);
        self.rope_keys.insert(key, self.rope_tables.len() - 1);
        Ok(self.rope_tables.len() - 1)
    }

    fn alias(&mut self, from: &str, to: &str) -> Result<()> {
        let v = self.get(from)?;
        self.names.insert(to.to_string(), v);
        Ok(())
    }

    fn rope(&mut self, x: &str, out: &str, layer: usize, theta: f32) -> Result<()> {
        if theta == 0.0 {
            return self.alias(x, out);
        }
        let meta = self.be.meta.as_ref().ok_or_else(|| anyhow!("model metadata not loaded"))?;
        let head_dim = meta.get_head_dim(layer);
        let rot_dim = self.be.rope_dim.filter(|&d| d > 0 && d < head_dim).unwrap_or(head_dim);
        let table = self.rope_table(rot_dim, theta)?;
        let xv = self.get(x)?;
        let o = self.new_value(out, self.width(xv), Rows::Tokens);
        self.ops.push(DeviceOp::Rope { x: xv, out: o, head_dim, rot_dim, neox: self.be.use_neox_rope, table });
        Ok(())
    }

    fn op(&mut self, op: &Operator, rows_of: &dyn Fn(&str) -> Option<usize>) -> Result<()> {
        let meta = self.be.meta.as_ref().ok_or_else(|| anyhow!("model metadata not loaded"))?;
        match op {
            Operator::RMSNorm { input, weight, output, eps } => {
                let x = self.get(input)?;
                self.vector(weight)?;
                let o = self.new_value(output, self.width(x), self.values[x].rows);
                self.ops.push(DeviceOp::RmsNorm { x, weight: weight.clone(), eps: *eps, out: o });
            }
            Operator::AddRmsNorm { lhs, rhs, weight, eps, sum_output, output } => {
                let (a, b) = (self.get(lhs)?, self.get(rhs)?);
                self.vector(weight)?;
                let (w, rows) = (self.width(a), self.values[a].rows);
                let sum = self.new_value(sum_output, w, rows);
                let o = self.new_value(output, w, rows);
                self.ops.push(DeviceOp::AddRmsNorm { a, b, weight: weight.clone(), eps: *eps, sum, out: o });
            }
            Operator::MatMul { input, weight, bias, output } => {
                let n = rows_of(weight).ok_or_else(|| anyhow!("weight {weight} is not resident on the device"))?;
                let mut x = self.get(input)?;
                if (output == "logits" || output == "raw_logits") && self.values[x].rows == Rows::Tokens {
                    let last = self.new_value(&format!("{input}#last"), self.width(x), Rows::Seqs);
                    self.ops.push(DeviceOp::GatherLast { x, out: last });
                    x = last;
                }
                if let Some(b) = bias {
                    self.vector(b)?;
                }
                let o = self.new_value(output, n, self.values[x].rows);
                self.ops.push(DeviceOp::MatMul { x, weight: weight.clone(), bias: bias.clone(), out: o });
            }
            Operator::ExtractQGate { input, output_q, layer_idx, .. } => {
                let x = self.get(input)?;
                if self.width(x) != meta.n_heads * meta.get_head_dim(*layer_idx) {
                    return Err(anyhow!("gated query projection (q and gate fused)"));
                }
                self.alias(input, output_q)?;
            }
            Operator::Rope { q, k, output_q, output_k, layer_idx, rope_theta } => {
                self.rope(q, output_q, *layer_idx, *rope_theta)?;
                self.rope(k, output_k, *layer_idx, *rope_theta)?;
            }
            Operator::RopeQ { q, output_q, layer_idx, rope_theta } => self.rope(q, output_q, *layer_idx, *rope_theta)?,
            Operator::RopeSkip { q, k, output_q, output_k } => {
                self.alias(q, output_q)?;
                self.alias(k, output_k)?;
            }
            Operator::PagedAttention { q, k, v, output, layer_idx, .. } => {
                let l = *layer_idx;
                if meta.is_kv_shared(l) {
                    return Err(anyhow!("layer {l} reads another layer's KV cache"));
                }
                if meta.ple_dim.is_some() {
                    return Err(anyhow!("per-layer-embedding attention (normalized values)"));
                }
                let traced = meta.traced_attention.get(l);
                if traced.is_some_and(|a| !a.sinks.is_empty() || !a.slopes.is_empty() || a.chunk.is_some() || a.token_mask) {
                    return Err(anyhow!("attention scores with sinks, slopes, chunks or a mask computed from the tokens"));
                }
                let (q, k, v) = (self.get(q)?, self.get(k)?, self.get(v)?);
                let head_dim = meta.get_head_dim(l);
                if head_dim == 0 || self.width(q) % head_dim != 0 || self.width(k) % head_dim != 0 {
                    return Err(anyhow!("layer {l}: q/k widths are not whole heads of {head_dim}"));
                }
                let scale = match meta.get_attention_scale(l) {
                    Some(s) => s,
                    None => (1.0 / (head_dim as f64).sqrt()) as f32,
                };
                let width = self.width(q);
                let o = self.new_value(output, width, Rows::Tokens);
                self.ops.push(DeviceOp::Attention {
                    q,
                    k,
                    v,
                    out: o,
                    kv_layer: l,
                    n_heads: width / head_dim,
                    n_kv_heads: self.width(k) / head_dim,
                    head_dim,
                    scale,
                    window: meta.get_sliding_window_len(l),
                    softcap: traced.map_or(self.be.attn_softcap, |a| a.softcap),
                });
            }
            Operator::GatedActivation { gate, up, act, output } => {
                let (g, u) = (self.get(gate)?, self.get(up)?);
                let act = match act {
                    HiddenAct::SiLU => GateKind::Silu,
                    HiddenAct::GeLU => GateKind::GeluTanh,
                    HiddenAct::GeLUExact => bail!("exact GELU has no Vulkan kernel"),
                    HiddenAct::ReLU2 => GateKind::Relu2,
                };
                let o = self.new_value(output, self.width(g), self.values[g].rows);
                self.ops.push(DeviceOp::GatedAct { gate: g, up: u, act, out: o });
            }
            other => {
                let name = format!("{other:?}");
                return Err(anyhow!("op {} has no device kernel", name.split([' ', '{', '(']).next().unwrap_or("?")));
            }
        }
        Ok(())
    }
}

impl CandleBackend {
    /// Compiles the graph into a device program when every op after the
    /// embedding has a device kernel. Logs and returns why not otherwise.
    pub(super) fn plan_vulkan_resident(&mut self) -> Result<Option<String>> {
        self.vk_resident = None;
        let Some(vk) = self.vulkan.clone() else { return Ok(None) };
        if std::env::var("LLM_VULKAN_RESIDENT").as_deref() == Ok("0") {
            println!("  [vulkan] device-resident execution off (LLM_VULKAN_RESIDENT=0): per-op execution");
            return Ok(None);
        }
        match self.compile_resident(&vk) {
            Ok(res) => {
                println!("  [vulkan] whole-step device execution: {} ops in one submit per step", res.0);
                self.vk_resident = Some(parking_lot::Mutex::new(res.1));
            }
            Err(e) => {
                println!("  [vulkan] per-op execution (device program unavailable: {e:#})");
                return Ok(Some(format!("{e:#}")));
            }
        }
        Ok(None)
    }

    /// Whether every op has a device kernel, before any weight is uploaded.
    pub(super) fn vulkan_can_run_whole_steps(&self) -> Result<()> {
        self.resident_spec(&|name| self.host_matmul_rows(name)).map(|_| ())
    }

    /// Output features of a matmul weight as the upload will read it.
    fn host_matmul_rows(&self, name: &str) -> Option<usize> {
        let cached = self.qmatmul_cache.lock().get(name).cloned();
        let rows = |t: &Tensor, dim| t.dim(dim).ok();
        match cached {
            Some(QMatMul::QTensor(qt)) => qt.shape().dims2().ok().map(|(n, _)| n),
            Some(QMatMul::Tensor(t)) | Some(QMatMul::TensorF16(t)) => rows(&t, 0),
            None => {
                let t = self.get_weight(name, &mut HashMap::new()).ok()?;
                rows(&t, usize::from(self.pretransposed_matmul_weights.contains(name)))
            }
        }
    }

    fn compile_resident(&self, vk: &std::sync::Arc<llm_kernel::VulkanContext>) -> Result<(usize, Resident)> {
        let (spec, res) = self.resident_spec(&|name| vk.weight_shape(name).map(|(n, _)| n))?;
        let n_ops = spec.ops.len();
        let (embed_weight, hidden, vocab) = res;
        Ok((n_ops, Resident { program: DeviceProgram::new(vk, spec)?, embed_weight, hidden, vocab }))
    }

    /// The device program and (embedding weight, width, vocabulary);
    /// `rows_of` gives a matmul weight's output features.
    fn resident_spec(&self, rows_of: &dyn Fn(&str) -> Option<usize>) -> Result<(ProgramSpec, (String, usize, usize))> {
        let graph = self.graph.as_ref().ok_or_else(|| anyhow!("compute graph not built"))?;
        let meta = self.meta.as_ref().ok_or_else(|| anyhow!("model metadata not loaded"))?;
        if meta.has_vision_encoder || meta.has_audio_encoder {
            return Err(anyhow!("media encoders splice into the embeddings on the host"));
        }
        let Some((Operator::Embed { input_ids, weight: embed_weight, output }, rest)) = graph.ops.split_first() else {
            return Err(anyhow!("graph does not start with a token embedding"));
        };
        if input_ids != "input_ids" {
            return Err(anyhow!("embedding reads `{input_ids}`, not the step's token ids"));
        }
        let mut c = Compiler {
            be: self,
            values: Vec::new(),
            names: HashMap::new(),
            ops: Vec::new(),
            vectors: HashMap::new(),
            rope_tables: Vec::new(),
            rope_keys: HashMap::new(),
            weights: HashMap::new(),
        };
        let table = self.get_weight(embed_weight, &mut c.weights)?;
        let (vocab_rows, hidden) = table.dims2()?;
        drop(table);
        let input = c.new_value(output, hidden, Rows::Tokens);
        for (i, op) in rest.iter().enumerate() {
            c.op(op, rows_of).map_err(|e| anyhow!("graph op {}: {e:#}", i + 1))?;
        }
        let out = c.get("logits")?;
        let vocab = c.width(out);
        if c.values[out].rows != Rows::Seqs {
            return Err(anyhow!("logits are not one row per sequence"));
        }
        if vocab == 0 || vocab_rows == 0 {
            return Err(anyhow!("empty vocabulary"));
        }
        let spec = ProgramSpec {
            values: c.values,
            input,
            output: out,
            ops: c.ops,
            vectors: c.vectors,
            rope_tables: c.rope_tables,
            block_size: self.kv_config.block_size,
        };
        Ok((spec, (embed_weight.clone(), hidden, vocab)))
    }

    /// One step on the device program: `(1, output rows, vocab)` logits.
    /// Positions come from the host KV bookkeeping (`seq_len_before`).
    pub(super) fn resident_logits(&self, res: &mut Resident, batch: &BatchInput, seq_len_before: &[usize]) -> Result<Tensor> {
        let num_seqs = batch.seq_ids.len();
        let total = batch.token_ids.len();
        let mut lc = HashMap::new();
        let table = self.get_weight(&res.embed_weight, &mut lc)?;
        let ids = Tensor::new(batch.token_ids.as_slice(), table.device())?;
        let input: Vec<f32> = table.index_select(&ids, 0)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        if input.len() != total * res.hidden {
            return Err(anyhow!("embedding produced {} values for {total} tokens of width {}", input.len(), res.hidden));
        }
        let mut positions = Vec::with_capacity(total);
        let mut token_seq = Vec::with_capacity(total);
        for i in 0..num_seqs {
            let (a, b) = (batch.cu_seqlens[i], batch.cu_seqlens[i + 1]);
            if b <= a {
                return Err(anyhow!("sequence at batch index {i} has no tokens"));
            }
            for off in 0..(b - a) {
                positions.push(seq_len_before[i] as u32 + off);
                token_seq.push(i as u32);
            }
        }
        let last: Vec<u32> = batch.output_rows().iter().map(|o| o.1).collect();
        let out = res.program.run(&StepInput {
            input: &input,
            positions: &positions,
            token_seq: &token_seq,
            last_token: &last,
            block_tables: &batch.block_tables,
        })?;
        Ok(Tensor::from_vec(out, (1, last.len(), res.vocab), &self.device)?)
    }
}
