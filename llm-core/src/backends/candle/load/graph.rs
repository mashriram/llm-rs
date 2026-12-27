//! Compute-graph construction: a native graph from recognised tensor names,
//! or an exported ATen IR graph (fused into native ops), then elementwise
//! fusion.

use super::super::*;

/// What `LLM_USE_ATEN_IR` asks for: a traced graph (`1`), never one (`0`), or
/// `None` for one where it is needed or already there.
pub(super) fn traced_graph_choice() -> Result<Option<bool>> {
    match std::env::var("LLM_USE_ATEN_IR").map(|v| v.to_ascii_lowercase()).as_deref() {
        Err(_) | Ok("") => Ok(None),
        Ok("1" | "true" | "yes") => Ok(Some(true)),
        Ok("0" | "false" | "no") => Ok(Some(false)),
        Ok(other) => bail!("LLM_USE_ATEN_IR is {other:?}: use 1 for a traced graph or 0 for a native one"),
    }
}

/// Traces the model at `dir` with its own (transformers) code into
/// `graph.ir.json` beside it.
pub(super) fn export_aten_ir(dir: &Path) -> Result<()> {
    // Part of this program, so that it runs from any folder and never
    // executes a file that happens to lie in the current one.
    const EXPORTER: &str = include_str!("../../../../../scripts/export_aten_ir.py");
    const RUN: &str = "import sys; sys.path = [p for p in sys.path if p]; exec(sys.stdin.read())";
    let python = if cfg!(windows) { "python" } else { "python3" };
    println!("  [aten-ir] exporting the graph of {} with {python}...", dir.display());
    let needs = format!("needs `{python}` on the PATH with the packages torch, transformers and safetensors");
    let mut child = std::process::Command::new(python)
        .args(["-c", RUN, "text", "--model"])
        .arg(dir)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| anyhow!("exporting the graph of a Hugging Face model {needs}: {e}"))?;
    // An error here means that it ended early; its status says so too.
    let sent = child.stdin.take().map(|mut pipe| std::io::Write::write_all(&mut pipe, EXPORTER.as_bytes()));
    let status = child.wait()?;
    if !status.success() || !matches!(sent, Some(Ok(()))) {
        bail!("exporting the graph of {} failed ({status}); it {needs}", dir.display());
    }
    Ok(())
}

impl CandleBackend {
    /// The model's compute graph, from `graph.ir.json` when present (or
    /// auto-exported) and otherwise from the checkpoint's tensor names.
    pub(super) fn build_model_graph(
        &mut self,
        path: &Path,
        is_gguf: bool,
        meta: &mut ModelMeta,
        weights: &mut HashMap<String, Tensor>,
        quantized_weights: &HashMap<String, candle_core::quantized::QTensor>,
        packed_qmatmuls: HashMap<String, QMatMul>,
    ) -> Result<(ComputeGraph, Option<IrCheck>)> {
        // Build graph from ALL known weight names (dense + packed QMatMul + GGUF QTensor)
        let names: Vec<String> = if weights.is_empty() && packed_qmatmuls.is_empty() && self.group_q4.is_empty() {
            quantized_weights.keys().chain(self.host_tables.keys()).chain(&self.tied_table).cloned().collect()
        } else {
            let mut n: Vec<String> = weights.keys().cloned().collect();
            n.extend(packed_qmatmuls.keys().cloned());
            n.extend(self.group_q4.keys().cloned());
            n.extend(self.host_tables.keys().cloned());
            n
        };
        if !packed_qmatmuls.is_empty() {
            self.qmatmul_cache.lock().extend(packed_qmatmuls);
        }
        // Check for a declarative Graph IR sidecar (`graph.ir.json`) exported from
        // HF/PyTorch/ONNX, or automatically export via `scripts/export_aten_ir.py text`
        // when `LLM_USE_ATEN_IR=1` or when the native graph does not cover an HF
        // architecture (`hf.rs`). Any ATen `causal_lm` graph is fused into our native
        // `PagedAttention` + `MatMul` + `Embed` ops with zero per-model Rust code.
        let ir_dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
        let ir_path = ir_dir.join(crate::graph::GRAPH_IR_FILENAME);
        let choice = traced_graph_choice()?;
        let force_aten_ir = choice == Some(true);

        if force_aten_ir && !ir_path.exists() && !is_gguf && path.is_dir() {
            export_aten_ir(path)?;
        }

        let mut traced = None;
        let mut load_and_fuse_ir = |ir_file: &Path,
                                weights_map: &mut HashMap<String, Tensor>,
                                dev: &Device,
                                meta_ref: &ModelMeta|
         -> Result<(ComputeGraph, Option<IrCheck>)> {
            let mut ir = crate::graph::GraphIr::from_file(ir_file)?;
            if !is_gguf {
                ir.check_checkpoint(ir_dir)?;
            }
            let consts_path = ir_file.with_file_name("graph.ir.constants.safetensors");
            if consts_path.exists() {
                // Load on the host first: a large lifted constant is usually a
                // copy of a checkpoint tensor (tied weights an exporter could
                // not name-match). A bit-identical checkpoint tensor (after
                // casting the constant to its dtype) is aliased instead, so
                // the copy never reaches device memory. Small constants
                // (scales, inv_freq) move to the device as-is.
                let consts = crate::loader::safetensors::load_filtered(&consts_path, &Device::Cpu, |_| true)
                    .map_err(|e| anyhow!("loading IR constants {}: {e}", consts_path.display()))?;
                for (k, v) in consts {
                    let mut aliased = None;
                    if v.elem_count() >= 1 << 16 {
                        for (name, w) in weights_map.iter() {
                            if name != &k && w.dims() == v.dims() && w.dtype() != DType::U8 {
                                let same = v
                                    .to_dtype(w.dtype())
                                    .and_then(|c| c.eq(&w.to_device(&Device::Cpu)?))
                                    .and_then(|m| m.to_dtype(DType::F32)?.min_all()?.to_scalar::<f32>())
                                    .map(|m| m == 1.0)
                                    .unwrap_or(false);
                                if same {
                                    aliased = Some((name.clone(), w.clone()));
                                    break;
                                }
                            }
                        }
                    }
                    match aliased {
                        Some((src, w)) => {
                            println!("  [aten-ir] constant {k} is a copy of checkpoint tensor {src}: aliased (saves {:.2} GiB)",
                                (v.elem_count() * v.dtype().size_in_bytes()) as f64 / (1u64 << 30) as f64);
                            weights_map.insert(k, w);
                        }
                        None => {
                            weights_map.insert(k, llm_kernel::aten::moved(&v, dev)?);
                        }
                    }
                }
            }
            if ir.task == "causal_lm" {
                crate::graph::aten_mask::describe_attention(&mut ir)
                    .with_context(|| format!("the graph traced from this model's own code ({}) cannot run", ir_file.display()))?;
            }
            let stats = crate::graph::aten_fuse::fuse_causal_lm(&mut ir, meta_ref)?;
            traced = Some((stats.attention, stats.token_masks));
            if stats.sdpa_fused > 0 || stats.matmul_fused > 0 {
                println!(
                    "  [aten-ir] fused universal HF graph '{}': {} -> {} ops ({} PagedAttention, {} SSM primitives, {} RoPE, {} MatMul, {} RMSNorm, {} LayerNorm, {} SiLU, {} GeLU, {} Embed)",
                    ir.model_type, stats.ops_before, stats.ops_after, stats.sdpa_fused, stats.ssm_primitives_fused, stats.rope_fused, stats.matmul_fused, stats.rmsnorm_fused, stats.layernorm_fused, stats.silu_fused, stats.gelu_fused, stats.embed_fused
                );
                if std::env::var_os("LLM_ATEN_FUSE_REPORT").is_some() && !stats.unfused_aten_counts.is_empty() {
                    println!("  [aten-ir] remaining unfused ATen ops: {:?}", stats.unfused_aten_counts);
                }
            }
            tracing::info!(
                "Loaded declarative Graph IR from {} (model_type='{}', task='{}', {} operators)",
                ir_file.display(), ir.model_type, ir.task, ir.graph.ops.len()
            );
            let check = ir.check()?;
            Ok((ir.graph, check))
        };

        if self.tp_plan.is_some() && choice != Some(false) && (ir_path.exists() || force_aten_ir) {
            return Err(anyhow!(
                "tensor parallel needs the native graph; {} (or LLM_USE_ATEN_IR) selects a traced ATen graph, \
                 whose literal reshape sizes cannot run on a weight shard",
                ir_path.display()
            ));
        }
        let (mut graph, check) = if choice != Some(false) && ir_path.exists() {
            load_and_fuse_ir(&ir_path, weights, &self.device, &meta)?
        } else {
            let group = scan_tensors(&names)?;
            group.check_complete(meta)?;
            let g = build_graph(meta, &group);
            tracing::info!("Compute graph built: {} operators", g.ops.len());
            (g, None)
        };
        self.token_masks.clear();
        if let Some((attention, token_masks)) = traced {
            meta.follow_trace(attention);
            self.token_masks = token_masks;
        }
        if let Some(plan) = &self.tp_plan {
            let weight_len = |name: &str| -> Option<usize> {
                weights
                    .get(name)
                    .map(|t| t.elem_count())
                    .or_else(|| quantized_weights.get(name).map(|q| q.shape().elem_count()))
                    .or_else(|| self.host_tables.get(name).map(|t| t.dims().0 * t.dims().1))
            };
            plan.apply_to_graph(&mut graph, meta.hidden_dim, &weight_len)?;
        }
        let n_fused = crate::graph::fuse::fuse_elementwise(&mut graph);
        if n_fused > 0 {
            tracing::info!("Fused {n_fused} elementwise blocks (gated activation / residual+RMSNorm)");
        }

        Ok((graph, check))
    }

    /// Runs the text of a traced graph's sidecar, all but the last token as a
    /// prompt and then the last one, and fails when the logits are not the
    /// traced model's own.
    pub(super) fn run_ir_check(&self, check: &IrCheck) -> Result<()> {
        // No scheduler is running yet, so any id is free.
        const SEQ: crate::types::SeqId = 0;
        let n = check.tokens.len();
        let blocks = n.div_ceil(self.kv_cache_config().block_size.max(1)) as u32;
        let mut logits = Vec::new();
        for (from, to) in [(0, n - 1), (n - 1, n)] {
            let batch = BatchInput {
                seq_ids: vec![SEQ],
                token_ids: check.tokens[from..to].to_vec(),
                cu_seqlens: vec![0, (to - from) as u32],
                block_tables: vec![(0..blocks).collect()],
                is_prefill: vec![from == 0],
                media: vec![],
                need_logits: vec![true],
                sampling: vec![],
                penalty_tokens: vec![],
                guesses: Vec::new(),
                adapters: vec![],
            };
            logits = self.forward_pass(&batch)?.logits.and_then(|mut l| l.pop()).unwrap_or_default();
        }
        self.clear_sequence(SEQ);
        let (low, high) = check.logits.iter().fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
        let allowed = check.allowed(self.precision());
        let mut worst = 0f32;
        for (&id, want) in check.ids.iter().zip(&check.logits) {
            let got = logits.get(id).copied().unwrap_or(f32::NAN);
            let off = (got - want).abs() / (high - low);
            if !(off <= allowed) {
                bail!(
                    "this architecture runs through a graph traced from transformers, and the engine does not compute what \
                     the traced model does (logit {got} instead of {want}: {:.2}% of their range, at most {:.2}% is \
                     rounding): the model is not supported",
                    off * 100.0,
                    allowed * 100.0
                );
            }
            worst = worst.max(off);
        }
        println!("  [aten-ir] logits within {:.3}% of transformers' own (allowed: {:.2}%)", worst * 100.0, allowed * 100.0);
        Ok(())
    }

    /// The least exact number format that the loaded model computes with.
    fn precision(&self) -> Precision {
        let packed = !self.quantized_weights.is_empty() || self.qmatmul_cache.lock().values().any(|q| matches!(q, QMatMul::QTensor(_))) || !self.group_q4.is_empty();
        let kv = self.kv_cache_config().dtype;
        if packed || kv != KvDtype::F16 {
            Precision::Quantized
        } else if self.compute_dtype != DType::F32 || self.matmul_dtype != DType::F32 || self.vulkan.is_some() {
            Precision::Half
        } else {
            Precision::Full
        }
    }
}
