//! Execution of exported ATen IR graphs (`graph.ir.json`) and loading of
//! their safetensors weights.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};


use super::CandleBackend;
use crate::backends::attention::RmsNorm;
use crate::graph::Operator;
use crate::types::*;

impl CandleBackend {
    /// Execute any declarative `GraphIr` (e.g. exported from HF/PyTorch for
    /// TimesFM, Diffusion DiT/UNet, encoders, or novel architectures) directly
    /// tensor-in -> tensor-out using this backend's device and weight caches.
    ///
    /// On CUDA, fixed-shape runs are automatically captured and replayed via `IrGraphCache`.
    pub fn execute_ir_graph(
        &self,
        ir: &crate::graph::GraphIr,
        inputs: HashMap<String, Tensor>,
    ) -> Result<HashMap<String, Tensor>> {
        ir.validate()?;
        let outs = self
            .ir_graphs
            .lock()
            .run_or_capture(&self.device, inputs, |in_map| {
                self.execute_ir_graph_eager(ir, in_map)
            })?;
        let mut out_map = HashMap::with_capacity(ir.outputs.len());
        for (name, t) in ir.outputs.iter().zip(outs.into_iter()) {
            out_map.insert(name.clone(), t);
        }
        Ok(out_map)
    }

    pub(super) fn execute_ir_graph_eager(
        &self,
        ir: &crate::graph::GraphIr,
        inputs: HashMap<String, Tensor>,
    ) -> Result<Vec<Tensor>> {
        let mut activations = inputs;
        let mut local_cache: HashMap<String, Tensor> = HashMap::new();

        for op in &ir.graph.ops {
            if let Operator::Aten { target, args, kwargs, outputs } = op {
                let dev = self.device.clone();
                let seq_len = activations
                    .get("input_ids")
                    .and_then(|t| t.dims().last().copied())
                    .unwrap_or(1);
                crate::backends::aten::execute(
                    target, args, kwargs, outputs, &mut activations, &dev, seq_len,
                    |w| Ok(self.get_weight(w, &mut local_cache)?.to_device(&dev)?),
                )?;
                continue;
            }
            if crate::backends::ir_ops::try_execute_ir_op(
                op,
                &mut activations,
                |w| self.get_weight(w, &mut local_cache),
            )? {
                continue;
            }
            match op {
                Operator::MatMul { input, weight, bias, output } => {
                    let x = activations.get(input)
                        .ok_or_else(|| anyhow!("IR MatMul: missing input '{input}'"))?.clone();
                    let qm_opt = if self.explicit_dequantize {
                        None
                    } else {
                        self.qmatmul_cache.lock().get(weight).cloned()
                    };
                    let mut y = if let Some(w) = self.group_q4.get(weight) {
                        w.forward(&x.to_dtype(DType::F32)?)?
                    } else if let Some(qm) = qm_opt {
                        let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x };
                        crate::backends::moe::qmatmul_forward_any(&qm, &x_f32)?
                    } else {
                        let w = self.get_weight(weight, &mut local_cache)?.to_device(x.device())?;
                        let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x };
                        let w_f32 = if w.dtype() != DType::F32 { w.to_dtype(DType::F32)? } else { w };
                        let w_t = if self.pretransposed_matmul_weights.contains(weight) { w_f32 } else { w_f32.t()? };
                        let dims = x_f32.dims().to_vec();
                        let k = *dims.last().ok_or_else(|| anyhow!("IR MatMul: scalar input"))?;
                        let m: usize = dims[..dims.len() - 1].iter().product();
                        let out_2d = x_f32.contiguous()?.reshape((m, k))?.matmul(&w_t)?;
                        let n = out_2d.dim(1)?;
                        let mut out_dims = dims;
                        *out_dims.last_mut().unwrap() = n;
                        out_2d.reshape(out_dims.as_slice())?
                    };
                    if let Some(b_name) = bias {
                        let b = self.get_weight(b_name, &mut local_cache)?.to_device(y.device())?.to_dtype(y.dtype())?;
                        y = y.broadcast_add(&b)?;
                    }
                    activations.insert(output.clone(), y);
                }
                Operator::RMSNorm { input, weight, output, eps } => {
                    let x = activations.get(input)
                        .ok_or_else(|| anyhow!("IR RMSNorm: missing input '{input}'"))?.clone();
                    let w = self.get_weight(weight, &mut local_cache)?.to_device(x.device())?;
                    let y = RmsNorm::new(w, *eps as f64, false).forward(&x)?;
                    activations.insert(output.clone(), y);
                }
                Operator::Activation { input, output, act } => {
                    let x = activations.get(input)
                        .ok_or_else(|| anyhow!("IR Activation: missing input '{input}'"))?.clone();
                    let y = match act {
                        HiddenAct::SiLU => candle_nn::ops::silu(&x)?,
                        HiddenAct::GeLU => x.gelu()?,
                        HiddenAct::GeLUExact => x.gelu_erf()?,
                        HiddenAct::ReLU2 => x.relu()?.sqr()?,
                    };
                    activations.insert(output.clone(), y);
                }
                Operator::Add { lhs, rhs, output } => {
                    let l = activations.get(lhs).ok_or_else(|| anyhow!("IR Add: missing '{lhs}'"))?.clone();
                    let r = activations.get(rhs).ok_or_else(|| anyhow!("IR Add: missing '{rhs}'"))?.clone();
                    let r = if r.dtype() != l.dtype() { r.to_dtype(l.dtype())? } else { r };
                    activations.insert(output.clone(), l.broadcast_add(&r)?);
                }
                Operator::Mul { lhs, rhs, output } => {
                    let l = activations.get(lhs).ok_or_else(|| anyhow!("IR Mul: missing '{lhs}'"))?.clone();
                    let r = activations.get(rhs).ok_or_else(|| anyhow!("IR Mul: missing '{rhs}'"))?.clone();
                    let r = if r.dtype() != l.dtype() { r.to_dtype(l.dtype())? } else { r };
                    activations.insert(output.clone(), l.broadcast_mul(&r)?);
                }
                Operator::Scale { input, scale, output } => {
                    let x = activations.get(input).ok_or_else(|| anyhow!("IR Scale: missing '{input}'"))?.clone();
                    activations.insert(output.clone(), (x * (*scale as f64))?);
                }
                other => {
                    return Err(anyhow!(
                        "Operator {:?} requires autoregressive forward_pass (KV cache); not supported in stateless execute_ir_graph",
                        other
                    ));
                }
            }
        }

        let mut out_vec = Vec::with_capacity(ir.outputs.len());
        for name in &ir.outputs {
            let t = activations.remove(name)
                .ok_or_else(|| anyhow!("IR graph did not produce declared output '{name}'"))?;
            out_vec.push(t);
        }
        Ok(out_vec)
    }

    /// Load raw `.safetensors` weights from `model_dir` onto the best available
    /// hardware device (CUDA / Metal / CPU via `HardwareProfile`) for stateless
    /// `execute_ir_graph` execution (TimesFM, Diffusion, Encoders, etc.).
    pub fn load_safetensors_weights_for_ir(&mut self, model_dir: &Path) -> Result<Device> {
        let mut sf_files = Vec::new();
        let mut total_bytes = 0u64;
        for entry in std::fs::read_dir(model_dir)?.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                total_bytes += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                sf_files.push(p);
            }
        }
        if sf_files.is_empty() {
            return Err(anyhow!("No .safetensors files found in {}", model_dir.display()));
        }
        sf_files.sort();
        let profile = crate::profile::HardwareProfile::get();
        let target = profile.choose_device(total_bytes)
            .map_err(|e| anyhow!("Refusing to load IR weights: {e}"))?;
        let dev = match target {
            crate::profile::BackendChoice::Cuda => {
                let d = crate::backends::cuda_graph::open_cuda(0)?;
                #[cfg(feature = "cuda")]
                if let Device::Cuda(ref cd) = d {
                    // SAFETY: single-stream serialized execution; event tracking blocks CUDA graph capture.
                    unsafe { cd.cuda_stream().context().disable_event_tracking(); }
                }
                d
            }
            crate::profile::BackendChoice::Metal => Device::new_metal(0)?,
            crate::profile::BackendChoice::Vulkan | crate::profile::BackendChoice::Cpu => Device::Cpu,
        };
        self.device = dev.clone();
        self.compute_dtype = DType::F32;
        self.weights.clear();
        for sf in sf_files {
            let loaded = crate::loader::safetensors::load_filtered(&sf, &dev, |_| true)?;
            self.weights.extend(loaded);
        }
        Ok(dev)
    }
}
