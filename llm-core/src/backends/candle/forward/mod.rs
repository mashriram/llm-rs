//! One forward step over a packed (varlen) batch: validation, per-step
//! context, operator execution (eager, whole-graph or segmented CUDA graph),
//! and logits extraction.

use super::*;

mod attention;
mod elementwise;
mod embed;
mod matmul;
mod moe;
mod norm;
mod ple;
mod rope;
mod ssm;
mod step;

use step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn run_step(&self, batch: &BatchInput) -> Result<BatchOutput> {
        // SSM state pools replaced by growth stay alive until queued device
        // work is done; free them (and graphs captured against them) now.
        let retired = self.ssm_pool.lock().take_retired();
        if !retired.is_empty() {
            self.device.synchronize()?;
            drop(retired);
            self.decode_graphs.lock().clear();
            self.segment_graphs.lock().clear();
            crate::backends::cuda_graph::trim_graph_memory(&self.device);
        }
        // quant-performance-plan.md Phase 1.1: coarse wall-clock breakdown of
        // one forward_pass call (covers both prefill and decode - they share
        // this same code path, see the packed-batch comment below), gated
        // behind an env var so this instrumentation carries zero cost by
        // default. Buckets operator execution time by category rather than
        // timing every individual `Operator` variant, since that would mean
        // invasively wrapping every match arm; this still answers Phase 1.1's
        // question ("what fraction of a step is kernel time vs everything
        // else") without changing any actual execution logic.
        let profile_step = crate::profile::env_flag("LLM_PROFILE_STEP");
        let profile_t_entry = Instant::now();
        let mut profile_stage_times: HashMap<&'static str, Duration> = HashMap::new();
        if batch.seq_ids.is_empty() {
            return Err(anyhow!("empty batch: seq_ids is empty"));
        }
        // Validate the packed (varlen) batch shape up-front, before touching any
        // model state: `cu_seqlens` must have exactly one more entry than
        // `seq_ids` (N sequence boundaries for N sequences), and its last entry
        // must equal the total token count — otherwise the per-sequence slicing
        // done throughout this function (RoPE position ids, PagedAttention's
        // token-axis narrowing, next-token logit extraction) would silently read
        // out-of-range or mis-attributed data instead of erroring.
        let num_seqs = batch.seq_ids.len();
        let total_tokens = batch.token_ids.len();
        if batch.cu_seqlens.len() != num_seqs + 1 {
            return Err(anyhow!(
                "forward_pass: cu_seqlens length {} does not match seq_ids length {} + 1",
                batch.cu_seqlens.len(), num_seqs
            ));
        }
        if batch.cu_seqlens.last().copied() != Some(total_tokens as u32) {
            return Err(anyhow!(
                "forward_pass: cu_seqlens last entry ({:?}) does not match total token count ({})",
                batch.cu_seqlens.last(), total_tokens
            ));
        }
        for i in 0..num_seqs {
            let guesses = batch.guesses.get(i).copied().unwrap_or(0) as u32;
            if batch.cu_seqlens[i] + guesses >= batch.cu_seqlens[i + 1] {
                return Err(anyhow!("forward_pass: sequence at batch index {i} has no token besides {guesses} guesses"));
            }
        }
        let outputs = batch.output_rows();
        let graph = self.graph.as_ref().ok_or_else(|| anyhow!("Compute graph not built"))?;
        let meta = self.meta.as_ref().ok_or_else(|| anyhow!("Model metadata not loaded"))?;
        // HF Gemma's `(1 + weight)` RMSNorm offset is baked into weights once at
        // load time, so `forward_pass` has zero `is_gemma` branches.
        let is_gemma_hf = false;
        let kv_cache_mutex = self.kv_cache.as_ref().ok_or_else(|| anyhow!("KV Cache not initialized"))?;
        let mut kv_cache = kv_cache_mutex.lock();

        if tracing::enabled!(tracing::Level::TRACE)
            && batch.seq_ids[0] == 1
            && kv_cache.get_seq_len(batch.seq_ids[0]) == 0
        {
            for (idx, op) in graph.ops.iter().enumerate().take(60) {
                tracing::trace!("Graph OP idx={}: {:?}", idx, op);
            }
        }

        // Create a local clone of the deq_cache to avoid lock contention on every weight resolution
        let mut local_cache = {
            let cache = self.deq_cache.lock();
            cache.clone()
        };

        let dev = self.device.clone();

        if !batch.adapters.is_empty() && batch.adapters.len() != num_seqs {
            return Err(anyhow!(
                "BatchInput.adapters has {} entries but the batch has {} sequences",
                batch.adapters.len(), num_seqs
            ));
        }
        let step_adapters = self.step_adapters(batch, &dev)?;
        let has_adapters = !step_adapters.is_empty();
        let no_vk_groups: HashMap<usize, Vec<usize>> = HashMap::new();

        // Per-sequence media (prefill only). Validated up front so a request
        // carrying an image for a model without a vision encoder fails with a
        // clear message instead of silently generating text-only output.
        if !batch.media.is_empty() && batch.media.len() != num_seqs {
            return Err(anyhow!(
                "BatchInput.media has {} entries but the batch has {} sequences",
                batch.media.len(), num_seqs
            ));
        }
        let mut image_seqs: Vec<(usize, &[crate::types::MediaSource])> = Vec::new();
        let mut audio_seqs: Vec<(usize, &[crate::types::MediaSource])> = Vec::new();
        for (i, m) in batch.media.iter().enumerate() {
            if !batch.is_prefill.get(i).copied().unwrap_or(false) {
                continue;
            }
            if !m.images.is_empty() {
                if !meta.has_vision_encoder || self.vision_src.is_none() {
                    return Err(anyhow!(
                        "sequence {} has {} image(s) attached but this model has no loaded vision \
                         encoder (pass the matching mmproj / use a vision-capable checkpoint)",
                        batch.seq_ids[i], m.images.len()
                    ));
                }
                image_seqs.push((i, &m.images));
            }
            if !m.audio.is_empty() {
                if !meta.has_audio_encoder || self.audio_src.is_none() {
                    return Err(anyhow!(
                        "sequence {} has {} audio clip(s) attached but this model has no loaded \
                         audio encoder",
                        batch.seq_ids[i], m.audio.len()
                    ));
                }
                audio_seqs.push((i, &m.audio));
            }
        }
        let media_pre_divide = match meta.embed_scale {
            Some(s) if meta.ple_dim.is_none() && crate::types::is_gemma_arch(&meta.arch, &[]) => Some(s),
            _ => None,
        };

        // Per-op lists of activations whose last use is that op (frees VRAM
        // as early as possible). The graph is fixed after load, so this is
        // computed once, not rebuilt and rescanned on every token.
        let evict_plan = {
            let mut plan = self.evict_plan.lock();
            if plan.len() != graph.ops.len() {
                let mut last_use: HashMap<String, usize> = HashMap::new();
                for (idx, op) in graph.ops.iter().enumerate() {
                    for input in op.input_names() {
                        last_use.insert(input, idx);
                    }
                }
                let mut p: Vec<Vec<String>> = vec![Vec::new(); graph.ops.len()];
                for (name, idx) in last_use {
                    if name != "logits" {
                        p[idx].push(name);
                    }
                }
                *plan = std::sync::Arc::new(p);
            }
            plan.clone()
        };

        let compiled_qmatmul = {
            let mut plan = self.compiled_qmatmul.lock();
            if plan.len() != graph.ops.len() {
                let cache = self.qmatmul_cache.lock();
                let mut v: Vec<Option<candle_core::quantized::QMatMul>> = Vec::with_capacity(graph.ops.len());
                for op in &graph.ops {
                    if !self.explicit_dequantize {
                        if let Operator::MatMul { weight, .. } = op {
                            v.push(cache.get(weight).cloned());
                            continue;
                        }
                    }
                    v.push(None);
                }
                *plan = std::sync::Arc::new(v);
            }
            plan.clone()
        };

        if profile_step {
            profile_stage_times.insert("00_setup_before_op_loop", profile_t_entry.elapsed());
        }
        let profile_t_op_loop_start = Instant::now();

        static DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut dump_acts: Option<(Vec<String>, HashMap<String, Tensor>)> = match std::env::var("LLM_DUMP_ACTS") {
            Ok(_) if !DUMPED.swap(true, std::sync::atomic::Ordering::SeqCst) => Some((
                std::env::var("LLM_DUMP_MATCH").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect(),
                HashMap::new(),
            )),
            _ => None,
        };
        let has_dump = dump_acts.is_some();

        let graph_needs_position_ids = graph
            .ops
            .iter()
            .any(|o| matches!(o, Operator::Aten { .. }));

        // Vulkan: resident-weight MatMuls reading the same input (Q/K/V,
        // gate/up) run as one device submit; the leader op computes them all.
        let vk_followers: HashMap<usize, Vec<usize>> = match self.vulkan.as_ref() {
            Some(vk) => matmul_groups(&graph.ops, |w| vk.has_weight(w)),
            None => HashMap::new(),
        };

        // Shared op-range runner used by eager prefill/decode, whole-graph CUDA capture,
        // and piecewise/segmented CUDA capture.
        let no_merged = HashMap::new();
        let mut run_op_range = |ctx: &mut ExecContext,
                                op_range: std::ops::Range<usize>,
                                decode_positions: Option<&Tensor>,
                                paged_step: Option<&flash_paged::PagedStep>,
                                decode_seq_slots: Option<&Tensor>|
         -> Result<()> {
            if graph_needs_position_ids && !ctx.activations_mut().contains_key("position_ids") {
                let pos_t = if let Some(pos) = decode_positions {
                    // Pure on-GPU cast from captured decode positions (zero host sync).
                    pos.unsqueeze(0)?.to_dtype(DType::I64)?
                } else {
                    let mut pos_vec = Vec::with_capacity(total_tokens);
                    for (i, &sid) in batch.seq_ids.iter().enumerate() {
                        let start_pos = kv_cache.get_seq_len(sid) as i64;
                        let len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as i64;
                        for offset in 0..len {
                            pos_vec.push(start_pos + offset);
                        }
                    }
                    Tensor::from_vec(pos_vec, (1, total_tokens), &dev)?
                };
                ctx.insert("position_ids".to_string(), pos_t);
            }
            let st = Step {
                batch,
                meta,
                graph,
                outputs: &outputs,
                dev: &dev,
                compiled_qmatmul: &compiled_qmatmul,
                // Adapters act per layer: no fused multi-weight Vulkan groups.
                vk_followers: if has_adapters { &no_vk_groups } else { &vk_followers },
                merged: if has_adapters { &no_merged } else { &self.merged_matmuls },
                adapters: &step_adapters,
                image_seqs: &image_seqs,
                audio_seqs: &audio_seqs,
                media_pre_divide,
                is_gemma_hf,
                decode_positions,
                paged_step,
                decode_seq_slots,
                kv_cache: &kv_cache,
            };
            let mut rs = RangeState {
                local_cache: &mut local_cache,
                visual_segs: Vec::new(),
                visual_grids: Vec::new(),
                audio_segs: Vec::new(),
                media_spans: Vec::new(),
                angles_kept: Default::default(),
                cos_sin_step_cache: HashMap::new(),
                vk_pending: HashMap::new(),
                merged_pending: HashMap::new(),
            };

        // Execute operators sequentially over `op_range`
        for idx in op_range {
            let op = &graph.ops[idx];
            let profile_t_op_start = profile_step.then(Instant::now);
            match op {
                Operator::Embed { .. } | Operator::VisualEmbed { .. } | Operator::SpliceTensors { .. } | Operator::AudioEmbed { .. } | Operator::SpliceAudioTensors { .. } | Operator::DeepStackFuse { .. } => self.exec_embed(&st, &mut rs, ctx, idx, op)?,
                Operator::RMSNorm { .. } | Operator::AddRmsNorm { .. } => self.exec_norm(&st, &mut rs, ctx, idx, op)?,
                Operator::MatMul { .. } => self.exec_matmul(&st, &mut rs, ctx, idx, op)?,
                Operator::Rope { .. } | Operator::RopeQ { .. } | Operator::RopeSkip { .. } => self.exec_rope(&st, &mut rs, ctx, idx, op)?,
                Operator::PagedAttention { .. } | Operator::ExtractQGate { .. } => self.exec_attention(&st, &mut rs, ctx, idx, op)?,
                Operator::Activation { .. } | Operator::Mul { .. } | Operator::Add { .. } | Operator::GatedActivation { .. } | Operator::Softcap { .. } | Operator::Scale { .. } | Operator::TensorScale { .. } => self.exec_elementwise(&st, &mut rs, ctx, idx, op)?,
                Operator::PleInput { .. } | Operator::PleLayer { .. } => self.exec_ple(&st, &mut rs, ctx, idx, op)?,
                Operator::GatedDeltaNet { .. } | Operator::CausalConv1d { .. } | Operator::GatedDeltaRule { .. } | Operator::LinearRecurrence { .. } | Operator::Mamba2 { .. } => self.exec_ssm(&st, &mut rs, ctx, idx, op)?,
                Operator::MoE { .. } => self.exec_moe(&st, &mut rs, ctx, idx, op)?,
                Operator::AllReduce { input, output } => {
                    let tp = self.tp.as_ref().ok_or_else(|| anyhow!("AllReduce op without a tensor-parallel group"))?;
                    let x = ctx.get(input)?;
                    let (dt, dims) = (x.dtype(), x.dims().to_vec());
                    let mut buf: Vec<f32> = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                    tp.all_reduce_sum(&mut buf)?;
                    let y = Tensor::from_vec(buf, dims, x.device())?.to_dtype(dt)?;
                    ctx.insert(output.clone(), y);
                }
                Operator::Aten { target, args, kwargs, outputs } => {
                    crate::backends::aten::execute(
                        target,
                        args,
                        kwargs,
                        outputs,
                        ctx.activations_mut(),
                        &dev,
                        total_tokens,
                        |w_name| Ok(self.get_weight(w_name, rs.local_cache)?.to_device(&dev)?),
                    )?;
                }
                ir_op => {
                    let handled = crate::backends::ir_ops::try_execute_ir_op(
                        ir_op,
                        ctx.activations_mut(),
                        |w_name| self.get_weight(w_name, rs.local_cache),
                    )?;
                    if !handled {
                        return Err(anyhow!("Unsupported operator in forward_pass: {:?}", ir_op));
                    }
                }
            }

            if std::env::var_os("LLM_DEBUG_NAN").is_some() {
                let out_name = match op {
                    Operator::Embed { output, .. }
                    | Operator::RMSNorm { output, .. }
                    | Operator::MatMul { output, .. }
                    | Operator::PagedAttention { output, .. }
                    | Operator::Activation { output, .. }
                    | Operator::Mul { output, .. }
                    | Operator::Add { output, .. }
                    | Operator::Scale { output, .. }
                    | Operator::Softcap { output, .. }
                    | Operator::TensorScale { output, .. }
                    | Operator::GatedDeltaNet { output, .. }
                    | Operator::MoE { output, .. } => Some(output.as_str()),
                    _ => None,
                };
                if let Some(oname) = out_name {
                    if let Ok(t) = ctx.get(oname) {
                        if let Ok(v) = t.to_dtype(DType::F32).and_then(|x| x.flatten_all()?.to_vec1::<f32>()) {
                            if let Some(pos) = v.iter().position(|x| !x.is_finite()) {
                                eprintln!(
                                    "[LLM_DEBUG_NAN] FIRST non-finite at op #{idx} ({oname}, shape={:?}, dtype={:?}): val={} at flat_idx={pos}",
                                    t.dims(), t.dtype(), v[pos]
                                );
                                break;
                            }
                        }
                    }
                }
            }

            // Debug aid: LLM_DUMP_ACTS=<file.safetensors> LLM_DUMP_MATCH=<a,b>
            // saves matching activations of the FIRST forward pass.
            if let Some(dump) = dump_acts.as_mut() {
                for o in op.output_names() {
                    if dump.0.iter().any(|m| o.contains(m.as_str())) {
                        if let Ok(t) = ctx.get(&o) {
                            dump.1.insert(o.clone(), t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?);
                        }
                    }
                }
            }
            if let Some(t0) = profile_t_op_start {
                let cat = profile_operator_category(op);
                *profile_stage_times.entry(cat).or_insert(Duration::ZERO) += t0.elapsed();
            }

            // Evict tensors that are no longer needed
            for key in &evict_plan[idx] {
                ctx.remove(key);
            }
        }

            Ok(())
        };

        let make_fresh_ctx = |tokens_in: Tensor| -> Result<ExecContext> {
            let mut ctx = ExecContext::new();
            ctx.insert("input_ids".to_string(), tokens_in);
            if meta.has_vision_encoder {
                ctx.insert("pixel_values".to_string(), Tensor::zeros((1, 1), self.compute_dtype, &dev)?);
            }
            if meta.has_audio_encoder {
                ctx.insert("audio_values".to_string(), Tensor::zeros((1, 1), self.compute_dtype, &dev)?);
            }
            Ok(ctx)
        };

        // Pure decode step eligibility (1 new token per sequence, no media prefill).
        let is_pure_decode = !profile_step
            && !has_dump
            && total_tokens == num_seqs
            && num_seqs > 0
            && batch.is_prefill.iter().all(|&p| !p)
            && batch.media.iter().all(|m| m.images.is_empty() && m.audio.is_empty())
            // Captured graphs bake in the base weights only.
            && !has_adapters;

        let is_whole_cuda_graph = is_pure_decode
            && self.cuda_graph_eligible
            && !self.decode_graphs.lock().is_disabled();
        self.segment_graphs.lock().reap_disabled(&self.device);
        let is_segmented_cuda_graph = is_pure_decode
            && !self.cuda_graph_eligible
            && !self.cuda_graph_segments.is_empty()
            && !self.segment_graphs.lock().is_disabled();

        // Models with media encoders never compile to a device program.
        let logits = if let Some(res) = self.vk_resident.as_ref().filter(|_| !has_adapters) {
            let before: Vec<usize> = batch.seq_ids.iter().map(|&s| kv_cache.get_seq_len(s)).collect();
            let logits = self.resident_logits(&mut res.lock(), batch, &before)?;
            // The device keeps what lies between.
            if let Some((_, acts)) = dump_acts.as_mut() {
                acts.insert("logits".to_string(), logits.contiguous()?);
            }
            logits
        } else if is_whole_cuda_graph {
            let before: Vec<usize> = batch.seq_ids.iter().map(|&s| kv_cache.get_seq_len(s)).collect();
            let seq_slots = if self.has_ssm_ops {
                self.ssm_pool.lock().assign_slots(&batch.seq_ids)?
            } else {
                Vec::new()
            };
            let mut host = crate::backends::cuda_graph::DecodeStepHostInputs::build(
                &batch.token_ids,
                &batch.block_tables,
                &before,
                seq_slots,
            )?;
            for (&seq, p) in batch.seq_ids.iter().zip(host.positions.chunks_mut(1)) {
                self.shift_text_positions(seq, p);
            }
            let paged_gen = self.ensure_paged_kv_pools(meta, host.max_block + 1)?;
            let pool_gen = paged_gen ^ self.ssm_pool.lock().pool_gen().rotate_left(32);
            let mut cache = self.decode_graphs.lock();
            let captured = if let Some(out) = cache.try_replay(&host, pool_gen)? {
                Some(out)
            } else if cache.should_capture(&host) {
                match cache.warmup_and_capture(&dev, &host, pool_gen, |ids, pos, ps, ss| {
                    let mut ctx = make_fresh_ctx(ids.clone())?;
                    run_op_range(&mut ctx, 0..graph.ops.len(), Some(pos), Some(ps), ss)?;
                    ctx.get("logits")
                }) {
                    Ok(out) => Some(out),
                    // Capture needs extra VRAM for the graph's own activations.
                    // Out of memory there is not a reason to fail the request:
                    // release every captured graph and run this step eagerly.
                    Err(e) if format!("{e:?}").contains("OUT_OF_MEMORY") => {
                        tracing::warn!("CUDA graph capture ran out of VRAM ({e}); releasing captured graphs, running this step eagerly");
                        dev.synchronize()?;
                        cache.clear();
                        crate::backends::cuda_graph::trim_graph_memory(&dev);
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            if let Some(out) = captured {
                out
            } else {
                drop(cache);
                let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
                let paged_step = flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?;
                let seq_slots_t = if !host.seq_slots.is_empty() {
                    Some(Tensor::from_vec(host.seq_slots, num_seqs, &dev)?)
                } else {
                    None
                };
                let mut ctx = make_fresh_ctx(tokens_t)?;
                run_op_range(&mut ctx, 0..graph.ops.len(), None, Some(&paged_step), seq_slots_t.as_ref())?;
                ctx.get("logits")?
            }
        } else if is_segmented_cuda_graph {
            let before: Vec<usize> = batch.seq_ids.iter().map(|&s| kv_cache.get_seq_len(s)).collect();
            let seq_slots = if self.has_ssm_ops {
                self.ssm_pool.lock().assign_slots(&batch.seq_ids)?
            } else {
                Vec::new()
            };
            let mut host = crate::backends::cuda_graph::DecodeStepHostInputs::build(
                &batch.token_ids,
                &batch.block_tables,
                &before,
                seq_slots,
            )?;
            for (&seq, p) in batch.seq_ids.iter().zip(host.positions.chunks_mut(1)) {
                self.shift_text_positions(seq, p);
            }
            let paged_gen = self.ensure_paged_kv_pools(meta, host.max_block + 1)?;
            let pool_gen = paged_gen ^ self.ssm_pool.lock().pool_gen().rotate_left(32);
            let should_cap = self.segment_graphs.lock().should_capture(&host);
            if should_cap {
                self.segment_graphs.lock().prepare_step(&dev, &host)?;
                let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
                let eager_paged_step = flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?;
                let eager_seq_slots = if !host.seq_slots.is_empty() {
                    Some(Tensor::from_vec(host.seq_slots.clone(), num_seqs, &dev)?)
                } else {
                    None
                };
                let mut ctx = make_fresh_ctx(tokens_t)?;
                for seg in &self.cuda_graph_segments {
                    match seg {
                        crate::backends::cuda_graph::ExecSegment::Eager { op_idx } => {
                            run_op_range(
                                &mut ctx,
                                *op_idx..(*op_idx + 1),
                                None,
                                Some(&eager_paged_step),
                                eager_seq_slots.as_ref(),
                            )?;
                        }
                        crate::backends::cuda_graph::ExecSegment::CaptureSafe {
                            seg_idx,
                            start_op,
                            end_op,
                            live_ins,
                            live_outs,
                        } => {
                            let mut in_tensors = Vec::with_capacity(live_ins.len());
                            for name in live_ins {
                                in_tensors.push((name.clone(), ctx.get(name)?));
                            }
                            let outs = self.segment_graphs.lock().run_or_capture_segment(
                                &dev,
                                &host,
                                pool_gen,
                                *seg_idx,
                                &in_tensors,
                                live_outs,
                                |in_bufs, ids, pos, ps, ss| {
                                    let mut sub_ctx = make_fresh_ctx(ids.clone())?;
                                    for (n, t) in in_bufs {
                                        sub_ctx.insert(n.clone(), t.clone());
                                    }
                                    run_op_range(&mut sub_ctx, *start_op..*end_op, Some(pos), Some(ps), ss)?;
                                    live_outs
                                        .iter()
                                        .map(|n| Ok((n.clone(), sub_ctx.get(n)?)))
                                        .collect()
                                },
                            )?;
                            for (n, t) in outs {
                                ctx.insert(n, t);
                            }
                        }
                    }
                }
                ctx.get("logits")?
            } else {
                let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
                let paged_step = flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?;
                let seq_slots_t = if !host.seq_slots.is_empty() {
                    Some(Tensor::from_vec(host.seq_slots, num_seqs, &dev)?)
                } else {
                    None
                };
                let mut ctx = make_fresh_ctx(tokens_t)?;
                run_op_range(&mut ctx, 0..graph.ops.len(), None, Some(&paged_step), seq_slots_t.as_ref())?;
                ctx.get("logits")?
            }
        } else {
            let tokens_t = Tensor::new(batch.token_ids.as_slice(), &dev)?.reshape((1, total_tokens))?;
            let paged_step = if self.use_paged_kv {
                let before: Vec<usize> = batch.seq_ids.iter().map(|&s| kv_cache.get_seq_len(s)).collect();
                Some(flash_paged::PagedStep::build(&batch.cu_seqlens, &batch.block_tables, &before, &dev)?)
            } else {
                None
            };
            let seq_slots_t = if is_pure_decode && self.has_ssm_ops {
                let slots = self.ssm_pool.lock().assign_slots(&batch.seq_ids)?;
                Some(Tensor::from_vec(slots, num_seqs, &dev)?)
            } else {
                None
            };
            let mut ctx = make_fresh_ctx(tokens_t)?;
            run_op_range(&mut ctx, 0..graph.ops.len(), None, paged_step.as_ref(), seq_slots_t.as_ref())?;
            ctx.get("logits")?
        };

        if let (Some((_, acts)), Ok(path)) = (dump_acts.take(), std::env::var("LLM_DUMP_ACTS")) {
            candle_core::safetensors::save(&acts, &path)?;
            eprintln!("[LLM_DUMP_ACTS] wrote {} tensors to {path}", acts.len());
        }
        if profile_step {
            profile_stage_times.insert("01_op_loop_total", profile_t_op_loop_start.elapsed());
        }
        let profile_t_post_loop_start = Instant::now();

        self.causal_mask_cache.lock().clear();

        // Update sequence lengths in KV cache after all layers have processed the batch
        for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
            let start_offset = batch.cu_seqlens[i] as usize;
            let end_offset = batch.cu_seqlens[i+1] as usize;
            let num_tokens = end_offset - start_offset;
            let seq_len_before = kv_cache.get_seq_len(seq_id);
            kv_cache.set_seq_len(seq_id, seq_len_before + num_tokens);
        }

        // Extract logits for next token prediction.
        //
        // `logits` is `(1, total_tokens, vocab)`, the whole batch packed as a
        // single row, or already reduced to the output rows.
        let n_rows = outputs.len();
        let rows = if logits.dim(1)? == n_rows {
            logits.squeeze(0)?
        } else {
            let at: Vec<u32> = outputs.iter().map(|o| o.1).collect();
            let idx = Tensor::from_vec(at, n_rows, logits.device())?;
            logits.squeeze(0)?.contiguous()?.index_select(&idx, 0)?
        };
        // Argmax on the device for every row; only the ids cross to the
        // host. A row of nothing but NaN has no token: its logits go back, and
        // the caller's own sampling refuses them for that sequence alone.
        let best = llm_kernel::fused_step::argmax_rows(&rows)?;
        let mut next_tokens: Vec<TokenId> = best.iter().map(|t| t.unwrap_or_default()).collect();
        // Rows with sampling params are drawn on the device in one batch.
        let sampled_rows: Vec<usize> = (0..n_rows).filter(|&r| matches!(batch.sampling.get(outputs[r].0), Some(Some(_)))).collect();
        if !sampled_rows.is_empty() {
            let idx = Tensor::from_vec(sampled_rows.iter().map(|&i| i as u32).collect::<Vec<_>>(), sampled_rows.len(), rows.device())?;
            let sub = rows.index_select(&idx, 0)?;
            let params: Vec<SampleParams> = sampled_rows.iter().filter_map(|&r| batch.sampling[outputs[r].0].clone()).collect();
            let hist: Vec<Vec<TokenId>> = sampled_rows
                .iter()
                .map(|&r| {
                    let (i, at) = outputs[r];
                    let mut said = batch.penalty_tokens.get(i).cloned().unwrap_or_default();
                    // The guesses up to this row count as said.
                    if !said.is_empty() {
                        let guesses = batch.guesses.get(i).copied().unwrap_or(0) as u32;
                        said.extend_from_slice(&batch.token_ids[(batch.cu_seqlens[i + 1] - guesses) as usize..=at as usize]);
                    }
                    said
                })
                .collect();
            let drawn = crate::backends::gpu_sampler::sample_rows(&sub, &params, &hist)?;
            for (k, &i) in sampled_rows.iter().enumerate() {
                next_tokens[i] = drawn[k];
            }
        }
        // Full rows only for sequences that sample on the host.
        let wanted: Vec<u32> = (0..n_rows as u32)
            .filter(|&r| {
                batch.need_logits.is_empty()
                    || best[r as usize].is_none()
                    || batch.need_logits.get(outputs[r as usize].0).copied().unwrap_or(true)
            })
            .collect();
        let batch_logits: Vec<Vec<f32>> = if wanted.is_empty() {
            vec![Vec::new(); n_rows]
        } else {
            let idx = Tensor::from_vec(wanted.clone(), wanted.len(), rows.device())?;
            let fetched = rows.index_select(&idx, 0)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let mut out = vec![Vec::new(); n_rows];
            for (k, row) in wanted.into_iter().zip(fetched) {
                out[k as usize] = row;
            }
            out
        };

        if profile_step {
            profile_stage_times.insert("02_post_loop_logits_argmax", profile_t_post_loop_start.elapsed());
            let total = profile_t_entry.elapsed();
            let mut rows: Vec<(&str, Duration)> = profile_stage_times.into_iter().collect();
            rows.sort_by_key(|(name, _)| *name);
            eprintln!(
                "[LLM_PROFILE_STEP] seqs={} total_tokens={} total={:.3}ms",
                num_seqs, total_tokens, total.as_secs_f64() * 1000.0
            );
            for (name, dur) in &rows {
                eprintln!(
                    "[LLM_PROFILE_STEP]   {name:<28} {:>8.3}ms ({:>5.1}%)",
                    dur.as_secs_f64() * 1000.0,
                    100.0 * dur.as_secs_f64() / total.as_secs_f64().max(1e-9)
                );
            }
        }

        Ok(BatchOutput {
            seq_ids: batch.seq_ids.clone(),
            next_tokens,
            logits: Some(batch_logits),
        })
    }
}
