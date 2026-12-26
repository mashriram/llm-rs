//! Compute-graph construction: a native graph from recognised tensor names,
//! or an exported ATen IR graph (fused into native ops), then elementwise
//! fusion.

use super::super::*;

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
    ) -> Result<ComputeGraph> {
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
        // HF/PyTorch/ONNX, or automatically export with Python and PyTorch
        // when `LLM_USE_ATEN_IR=1` or when native `scan_tensors` does not recognize a
        // novel HF architecture. Any ATen `causal_lm` graph is fused into our native
        // `PagedAttention` + `MatMul` + `Embed` ops with zero per-model Rust code.
        let ir_dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
        let ir_path = ir_dir.join(crate::graph::GRAPH_IR_FILENAME);
        let force_aten_ir = matches!(
            std::env::var("LLM_USE_ATEN_IR").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );

        let try_auto_export_aten = |model_dir: &Path| -> Result<()> {
            // Part of this program, so that it runs from any folder and never
            // executes a file that happens to lie in the current one.
            const EXPORTER: &str = include_str!("../../../../../scripts/export_aten_ir.py");
            const RUN: &str = "import sys; sys.path = [p for p in sys.path if p]; exec(sys.stdin.read())";
            let python = if cfg!(windows) { "python" } else { "python3" };
            println!("  [aten-ir] exporting the graph of {} with {python}...", model_dir.display());
            let needs = format!("needs `{python}` on the PATH with the packages torch, transformers and safetensors");
            let mut child = std::process::Command::new(python)
                .args(["-c", RUN, "text", "--model"])
                .arg(model_dir)
                .stdin(std::process::Stdio::piped())
                .spawn()
                .map_err(|e| anyhow!("exporting the graph of a Hugging Face model {needs}: {e}"))?;
            // An error here means that it ended early; its status says so too.
            let sent = child.stdin.take().map(|mut pipe| std::io::Write::write_all(&mut pipe, EXPORTER.as_bytes()));
            let status = child.wait()?;
            if !status.success() || !matches!(sent, Some(Ok(()))) {
                return Err(anyhow!("exporting the graph of {} failed ({status}); it {needs}", model_dir.display()));
            }
            Ok(())
        };

        if force_aten_ir && !ir_path.exists() && !is_gguf && path.is_dir() {
            try_auto_export_aten(path)?;
        }

        let load_and_fuse_ir = |ir_file: &Path,
                                weights_map: &mut HashMap<String, Tensor>,
                                dev: &Device,
                                meta_ref: &ModelMeta|
         -> Result<ComputeGraph> {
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
                            weights_map.insert(k, v.to_device(dev)?);
                        }
                    }
                }
            }
            let mut ir = crate::graph::GraphIr::from_file(ir_file)?;
            let stats = crate::graph::aten_fuse::fuse_causal_lm(&mut ir, meta_ref);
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
            Ok(ir.graph)
        };

        if self.tp_plan.is_some() && (ir_path.exists() || force_aten_ir) {
            return Err(anyhow!(
                "tensor parallel needs the native graph; {} (or LLM_USE_ATEN_IR) selects a traced ATen graph, \
                 whose literal reshape sizes cannot run on a weight shard",
                ir_path.display()
            ));
        }
        let graph = if ir_path.exists() {
            load_and_fuse_ir(&ir_path, weights, &self.device, &meta)?
        } else {
            match scan_tensors(&names) {
                Ok(group) => {
                    let g = build_graph(&meta, &group);
                    tracing::info!("Compute graph built: {} operators", g.ops.len());
                    g
                }
                Err(scan_err) if !is_gguf && path.is_dir() && self.tp_plan.is_none() => {
                    tracing::warn!(
                        "Native graph scanner did not recognize {} ({scan_err}); falling back to universal HF ATen IR export",
                        path.display()
                    );
                    try_auto_export_aten(path)?;
                    load_and_fuse_ir(&ir_path, weights, &self.device, &meta)?
                }
                Err(scan_err) => return Err(scan_err),
            }
        };
        let mut graph = graph;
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

        Ok(graph)
    }
}
