//! Quantized weight preparation after the graph is installed: eager
//! dequantization or QMatMul caching, densifying unquantized matmuls, MoE
//! expert layout.

use super::super::*;
use candle_core::quantized::GgmlDType;

/// Whether rows of a `shape` table in `dtype` blocks can be read without
/// expanding it, and (when it is `multiplied` too) whether the quantized
/// matmul kernels of its device take its shape.
pub(super) fn readable_in_blocks(dtype: GgmlDType, shape: &candle_core::Shape, on_cpu: bool, multiplied: bool) -> bool {
    use GgmlDType::*;
    let Ok((rows, dim)) = shape.dims2() else { return false };
    let format = matches!(dtype, Q2K | Q3K | Q4K | Q5K | Q6K | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0);
    // CUDA's matmul kernels read 32 rows at a time (see below).
    let aligned = on_cpu || (rows % 32 == 0 && dim % 32 == 0);
    format && dim % dtype.block_size() == 0 && (!multiplied || aligned)
}

impl CandleBackend {
    /// `GroupQ4` layers serve plain `MatMul`s. Weights another operator reads
    /// too (experts, state-space mixers) go to the `QMatMul` cache instead.
    pub(super) fn repack_shared_group_q4(&mut self, graph: &ComputeGraph) -> Result<()> {
        let mut plain: std::collections::HashSet<&str> = Default::default();
        for op in &graph.ops {
            if let Operator::MatMul { weight, .. } = op {
                plain.insert(weight);
            }
        }
        let mut others: Vec<String> = self.group_q4.keys().filter(|n| !plain.contains(n.as_str())).cloned().collect();
        others.sort_unstable();
        for names in others.chunks(2 * crate::loader::gguf_map::load_threads()) {
            let codes: Vec<_> = names.iter().map(|n| self.group_q4.remove(n)).collect();
            let blocks = crate::loader::gguf_map::map_parallel(names.len(), |i| {
                let Some(w) = &codes[i] else { bail!("{}: weight vanished", names[i]) };
                let dense = w.dequantize()?;
                llm_kernel::linear::quantize_dense(&dense, candle_core::quantized::GgmlDType::Q4_0)?
                    .ok_or_else(|| anyhow!("{}: cannot repack a {:?} weight", names[i], dense.dims()))
            })?;
            for (name, q) in names.iter().zip(blocks) {
                let q = llm_kernel::linear::to_device(q, &self.device)?;
                self.qmatmul_cache.lock().insert(name.clone(), QMatMul::from_qtensor(q)?);
            }
        }
        if !self.group_q4.is_empty() {
            println!("  [matmul] {} 4-bit layers in their checkpoint's own groups", self.group_q4.len());
        }
        Ok(())
    }

    /// Caches every quantized weight in the form the forward pass uses.
    pub(super) fn prepare_quantized_weights(&mut self) -> Result<()> {
        // A matmul needs its whole weight in memory, also when it shares it
        // with a lookup.
        let multiplied: Vec<String> = self.graph.iter().flat_map(|g| &g.ops).filter_map(|op| match op {
            Operator::MatMul { weight, .. } if self.host_tables.contains_key(weight) => Some(weight.clone()),
            _ => None,
        }).collect();
        for name in multiplied {
            if let Some(table) = self.host_tables.remove(&name) {
                self.quantized_weights.insert(name, table.to_qtensor()?);
            }
        }
        if !self.host_tables.is_empty() {
            println!("  [weights] {} embedding table(s) read in place from the model file", self.host_tables.len());
        }
        // Eagerly pre-dequantize all weights in parallel/sequence into deq_cache to eliminate TTFT latency
        if !self.quantized_weights.is_empty() {
            if self.explicit_dequantize {
                println!("Eagerly dequantizing and caching {} GGUF weights...", self.quantized_weights.len());
                let mut local_cache = HashMap::new();
                let mut simulated_used = 0u64;
                
                // Sort weight names layer-wise to prioritize caching the earlier layers
                let mut names: Vec<String> = self.quantized_weights.keys().cloned().collect();
                names.sort_by(|a, b| {
                    let get_layer = |name: &str| -> usize {
                        if name.starts_with("model.layers.") {
                            let remain = &name["model.layers.".len()..];
                            if let Some(pos) = remain.find('.') {
                                if let Ok(idx) = remain[..pos].parse::<usize>() {
                                    return idx;
                                }
                            }
                        }
                        if name == "model.embed_tokens.weight" {
                            0
                        } else {
                            999 // put other weights (like lm_head or output norm) last
                        }
                    };
                    get_layer(a).cmp(&get_layer(b))
                });

                for name in &names {
                    if let Some(qt) = self.quantized_weights.get(name) {
                        let tensor_bytes = qt.shape().elem_count() as u64 * 2;
                        if simulated_used + tensor_bytes <= self.gpu_cache_budget {
                            simulated_used += tensor_bytes;
                            if let Err(e) = self.get_weight(name, &mut local_cache) {
                                println!("Warning: Eager dequantize failed for {}: {:?}", name, e);
                                // Fallback to CPU dequantize if GPU fails
                                if let Ok(t) = qt.dequantize(&Device::Cpu) {
                                    if let Ok(t) = t.to_dtype(self.compute_dtype) {
                                        local_cache.insert(name.clone(), t);
                                    }
                                }
                            }
                        } else {
                            // Dequantize to CPU directly for offloaded weights (never touch GPU)
                            if let Ok(t) = qt.dequantize(&Device::Cpu) {
                                if let Ok(t) = t.to_dtype(self.compute_dtype) {
                                    local_cache.insert(name.clone(), t);
                                }
                            } else {
                                println!("Warning: Eager CPU dequantize failed for {}", name);
                            }
                        }
                    }
                }
                println!("Eager dequantization loop done. local_cache len: {}. model.embed_tokens.weight cached: {}", local_cache.len(), local_cache.contains_key("model.embed_tokens.weight"));
                // Now transfer all local_cache entries to the Mutex deq_cache
                { let mut cache = self.deq_cache.lock();
                    *cache = local_cache.clone();
                }
                
                let mut gpu_count = 0;
                let mut gpu_bytes = 0u64;
                let mut cpu_count = 0;
                let mut cpu_bytes = 0u64;

                for tensor in local_cache.values() {
                    let bytes = tensor.shape().elem_count() as u64 * 2; // F16 = 2 bytes
                    if !tensor.device().is_cpu() {
                        gpu_count += 1;
                        gpu_bytes += bytes;
                    } else {
                        cpu_count += 1;
                        cpu_bytes += bytes;
                    }
                }

                println!("Eager dequantization finished.");
                println!("  - GPU (CUDA): {} weights ({:.2} GB / {:.2} MB)", gpu_count, gpu_bytes as f64 / 1e9, gpu_bytes as f64 / (1024.0 * 1024.0));
                println!("  - CPU (Offloaded): {} weights ({:.2} GB / {:.2} MB)", cpu_count, cpu_bytes as f64 / 1e9, cpu_bytes as f64 / (1024.0 * 1024.0));
                if cpu_count > 0 {
                    println!("Note: Model is not fully loadable on CUDA. Offloaded {:.1}% of weights to CPU.", (cpu_count as f64 / (gpu_count + cpu_count) as f64) * 100.0);
                } else {
                    println!("Success: Model is fully loaded on CUDA.");
                }
            } else {
                println!("Eagerly caching quantized weights and dequantizing embedding/norm weights...");
                let multiplied: std::collections::HashSet<String> = self.graph.iter().flat_map(|g| &g.ops).filter_map(|op| match op {
                    Operator::MatMul { weight, .. } => Some(weight.clone()),
                    _ => None,
                }).collect();
                let looked_up: std::collections::HashSet<String> = self.graph.iter().flat_map(|g| &g.ops).filter_map(|op| match op {
                    Operator::Embed { weight, .. } => Some(weight.clone()),
                    _ => None,
                }).collect();
                let mut local_deq = HashMap::new();
                let mut local_qmatmul = HashMap::new();
                
                let keys: Vec<String> = self.quantized_weights.keys().cloned().collect();
                for name in keys {
                    if let Some(qt) = self.quantized_weights.remove(&name) {
                        let name_lower = name.to_lowercase();
                        let is_embedding = name_lower.contains("embed") || name_lower.contains("embd");
                        // A word table stays in its blocks: rows are read from
                        // them, and a tied output layer multiplies by them.
                        let in_blocks = self.vulkan.is_none()
                            && looked_up.contains(&name)
                            && readable_in_blocks(qt.dtype(), qt.shape(), qt.device().is_cpu(), multiplied.contains(&name));
                        let is_non_matmul = (is_embedding && !in_blocks)
                            || name_lower.contains("norm") 
                            || name_lower.contains("bias") 
                            || name_lower.contains("scale")
                            || name_lower.contains("freq")
                            || name_lower.contains("rotors")
                            || name_lower.contains("rot")
                            || name_lower.contains("ssm_conv1d")
                            || name_lower.ends_with("ssm_a")
                            || name_lower.ends_with("ssm_d");

                        if is_non_matmul {
                            let target_dev = qt.device().clone();
                            let deq_res = qt.dequantize(&target_dev).or_else(|_| {
                                if !target_dev.is_cpu() {
                                    qt.dequantize(&Device::Cpu)
                                } else {
                                    Err(candle_core::Error::Msg("CPU dequantize failed".to_string()))
                                }
                            });
                            match deq_res {
                                Ok(t) => {
                                    // Looked-up rows go to the compute dtype
                                    // anyway; a table kept in F32 would take
                                    // more device memory than the layers of a
                                    // small model. One that is multiplied too
                                    // gets its dtype in `densify_unquantized_matmuls`.
                                    let t = if is_embedding && !multiplied.contains(&name) && !t.device().is_cpu() {
                                        let half = t.to_dtype(self.compute_dtype)?;
                                        drop(t);
                                        llm_kernel::weight_view::release_device_memory(&self.device)?;
                                        half
                                    } else {
                                        t
                                    };
                                    local_deq.insert(name.clone(), t);
                                }
                                Err(e) => {
                                    println!("Error: Failed to dequantize tensor {}: {:?}", name, e);
                                    self.quantized_weights.insert(name, qt);
                                }
                            }
                        } else {
                            // QMatMul requires a 2D matrix weight. On CUDA, candle-core's
                            // quantized matmul (MMQ) kernels can produce NaN when `out_dim`
                            // (rows) is not a multiple of 32 (e.g. Granite vocab_size=49156,
                            // GPT-2 50257, or models with added special tokens). Dequantize
                            // such unaligned matrices to dense tensors automatically so they
                            // run accurately on CUDA without NaN.
                            let dims = qt.shape().dims();
                            let unaligned_cuda_qmatmul = !qt.device().is_cpu()
                                && dims.len() == 2
                                && (dims[0] % 32 != 0 || dims[1] % 32 != 0);
                            if unaligned_cuda_qmatmul {
                                tracing::info!(
                                    "Dequantizing unaligned CUDA tensor {} ({:?}, {:?}) to dense tensor to avoid MMQ alignment NaN.",
                                    name, dims, qt.dtype()
                                );
                                match qt.dequantize(&qt.device()) {
                                    Ok(t) => { local_deq.insert(name.clone(), t); }
                                    Err(e) => {
                                        tracing::warn!("Failed to dequantize unaligned tensor {}: {:?}", name, e);
                                        self.quantized_weights.insert(name, qt);
                                    }
                                }
                            } else if dims.len() == 2 {
                                match QMatMul::from_arc(std::sync::Arc::new(qt)) {
                                    Ok(qmatmul) => {
                                        local_qmatmul.insert(name.clone(), qmatmul);
                                    }
                                    Err(e) => {
                                        tracing::warn!("QMatMul::from_arc failed for {}: {:?}", name, e);
                                    }
                                }
                            } else {
                                self.quantized_weights.insert(name, qt);
                            }
                        }
                    }
                }
                if let Some(table) = self.tied_table.take() {
                    let head = local_qmatmul.get("lm_head.weight").cloned();
                    local_qmatmul.insert(table, head.ok_or_else(|| anyhow!("the shared word table was not loaded"))?);
                }
                { let mut cache = self.deq_cache.lock();
                    *cache = local_deq;
                }
                { let mut cache = self.qmatmul_cache.lock();
                    *cache = local_qmatmul;
                }
                let gpu_deq_bytes = self.deq_cache.lock().values().map(|t| t.shape().elem_count() as u64 * 2).sum::<u64>();
                println!("Quantized weight loading finished.");
                println!("  - Cached standard GPU/device tensors (embed/norm): {} weights ({:.2} MB)", 
                         self.deq_cache.lock().len(), 
                         gpu_deq_bytes as f64 / (1024.0 * 1024.0));
                println!("  - Cached QMatMul layers: {} weights", self.qmatmul_cache.lock().len());
                self.densify_unquantized_matmuls()?;
                self.prepare_moe_experts()?;
            }
        }

        Ok(())
    }

    /// After the GGUF caches are filled: unquantized matmul weights (F16/BF16/
    /// F32 GGUF tensors, which candle wraps as an F32 `QMatMul::Tensor`) become
    /// dense, pre-transposed weights in `matmul_dtype`; tied embedding tables
    /// that double as the LM head are stored in `matmul_dtype` too. Truly
    /// quantized tensors keep their quantized kernels.
    pub(super) fn densify_unquantized_matmuls(&mut self) -> Result<()> {
        if self.device.is_cpu() || self.matmul_dtype == DType::F32 {
            return Ok(());
        }
        let mm_dt = self.matmul_dtype;
        let (matmul_names, embed_names): (std::collections::HashSet<String>, std::collections::HashSet<String>) =
            match self.graph.as_ref() {
                Some(g) => (
                    g.ops.iter().filter_map(|op| match op { Operator::MatMul { weight, .. } => Some(weight.clone()), _ => None }).collect(),
                    g.ops.iter().filter_map(|op| match op { Operator::Embed { weight, .. } => Some(weight.clone()), _ => None }).collect(),
                ),
                None => return Ok(()),
            };
        let mut moved = 0usize;
        {
            let mut qcache = self.qmatmul_cache.lock();
            let mut dq = self.deq_cache.lock();
            let names: Vec<String> = qcache.keys().cloned().collect();
            for name in names {
                let dense = match qcache.get(&name) {
                    Some(candle_core::quantized::QMatMul::Tensor(t)) | Some(candle_core::quantized::QMatMul::TensorF16(t)) => t.clone(),
                    _ => continue,
                };
                // Only weights consumed by `MatMul` ops (other ops, e.g. the
                // PLE projection, expect the original layout).
                if dense.rank() != 2 || embed_names.contains(&name) || !matmul_names.contains(&name) {
                    continue;
                }
                // Native F16 GGUF weights stay on the exact F32 path: BF16
                // would drop mantissa bits, and an overflow-guarded F16 GEMM
                // costs more launches than it saves. BF16 / genuine F32 data
                // become dense BF16.
                let native = native_half_dtype(&dense, mm_dt)?;
                if native == DType::F16 {
                    continue;
                }
                let keep_layout = matches!(self.device, Device::Cuda(_)); // see `dense.rs`
                let prepared = if keep_layout { dense.contiguous()? } else { dense.t()?.contiguous()? }.to_dtype(native)?;
                qcache.remove(&name);
                dq.insert(name.clone(), prepared);
                if !keep_layout {
                    self.pretransposed_matmul_weights.insert(name);
                }
                moved += 1;
            }
            for name in matmul_names.intersection(&embed_names) {
                if let Some(w) = dq.get(name) {
                    if w.dtype() == DType::F32 {
                        let c = w.to_dtype(native_half_dtype(w, mm_dt)?)?;
                        dq.insert(name.clone(), c);
                    }
                }
            }
        }
        if moved > 0 {
            println!("  [matmul] {moved} unquantized GGUF matmul weights -> dense {mm_dt:?}");
        }
        Ok(())
    }
}
