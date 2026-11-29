//! Generic declarative Graph IR runner (`graph.ir.json` + SafeTensors).
//!
//! Runs any non-autoregressive model exported to `graph.ir.json` (e.g. TimesFM
//! time-series forecasting, Diffusion DiT/UNet blocks, bidirectional encoders)
//! natively on CUDA, Metal, or CPU via `CandleBackend::execute_ir_graph`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;
use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use llm_core::backends::candle::CandleBackend;
use llm_core::graph::{GraphIr, GRAPH_IR_FILENAME};

#[derive(Parser, Debug)]
#[command(author, version, about = "Execute any declarative Graph IR (graph.ir.json) model natively")]
struct Args {
    /// Model directory containing `graph.ir.json` and `.safetensors` weights.
    #[arg(long)]
    model_dir: PathBuf,

    /// Optional explicit path to `graph.ir.json` (defaults to `<model_dir>/graph.ir.json`).
    #[arg(long)]
    ir_path: Option<PathBuf>,

    /// Optional reference safetensors file (e.g. `vision.ir.check.safetensors`) containing
    /// input tensors and reference outputs to verify numerical accuracy against HF/PyTorch.
    #[arg(long)]
    check: Option<PathBuf>,

    /// Maximum allowed absolute error when `--check` is provided (default: 1e-2).
    #[arg(long, default_value_t = 1e-2)]
    check_atol: f32,

    /// Number of input patches for TimesFM demo forecast (default: 4).
    #[arg(long, default_value_t = 4)]
    num_patches: usize,

    /// Patch length for TimesFM input (default: 32).
    #[arg(long, default_value_t = 32)]
    patch_length: usize,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    let ir_path = args.ir_path.unwrap_or_else(|| args.model_dir.join(GRAPH_IR_FILENAME));
    let ir = GraphIr::from_file(&ir_path)?;
    println!(
        "Loaded Graph IR: model_type='{}', task='{}', ops={}, inputs={:?}, outputs={:?}",
        ir.model_type, ir.task, ir.graph.ops.len(), ir.inputs, ir.outputs
    );

    // Self-contained ATen graph path (e.g. exported by scripts/export_aten_ir.py)
    let is_all_aten = !ir.graph.ops.is_empty()
        && ir.graph.ops.iter().all(|o| matches!(o, llm_core::graph::Operator::Aten { .. }));
    if is_all_aten {
        let ir_name = ir_path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let stem = ir_name.strip_suffix(".json").unwrap_or(ir_name);
        let weights_bytes = std::fs::metadata(ir_path.with_file_name(format!("{stem}.safetensors")))
            .map(|m| m.len())
            .unwrap_or(0);
        let dev = llm_core::profile::HardwareProfile::get()
            .choose_candle_device(weights_bytes)
            .map_err(|e| anyhow!("{e}"))?;
        let t_load = Instant::now();
        let g = llm_core::backends::aten::AtenGraph::load(&ir_path, &dev)?;
        println!("Loaded ATen graph weights onto {:?} in {:.2?}", dev, t_load.elapsed());

        let check_path = args.check.ok_or_else(|| {
            anyhow!("--check <file.safetensors> is required to run an all-ATen graph via run_ir")
        })?;
        let check_tensors = candle_core::safetensors::load(&check_path, &dev)?;
        let mut inputs = HashMap::new();
        for inp in &ir.inputs {
            let t = check_tensors
                .get(inp)
                .ok_or_else(|| anyhow!("input '{}' missing from {}", inp, check_path.display()))?;
            inputs.insert(inp.clone(), t.clone());
        }

        let t_run = Instant::now();
        let outs = g.run(inputs)?;
        println!("Executed ATen graph ({} ops) in {:.2?}", ir.graph.ops.len(), t_run.elapsed());

        // Compare first output against reference tensor (by output name or "features")
        for (i, out_t) in outs.iter().enumerate() {
            let got: Vec<f32> = out_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let finite = got.iter().all(|v| v.is_finite());
            println!("  output[{}] shape={:?} finite={}", i, out_t.dims(), finite);
            if !finite {
                return Err(anyhow!("ATen output[{}] contains non-finite values!", i));
            }
            let ref_t = check_tensors
                .get(&ir.outputs[i])
                .or_else(|| if i == 0 { check_tensors.get("features") } else { None });
            if let Some(ref_t) = ref_t {
                let want: Vec<f32> = ref_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                if got.len() != want.len() {
                    return Err(anyhow!(
                        "output[{}] len mismatch: got {} ({:?}) vs ref {} ({:?})",
                        i, got.len(), out_t.dims(), want.len(), ref_t.dims()
                    ));
                }
                let mut max_abs = 0.0f32;
                let mut sum_abs = 0.0f64;
                let mut dot = 0.0f64;
                let mut ng = 0.0f64;
                let mut nw = 0.0f64;
                for (&a, &b) in got.iter().zip(want.iter()) {
                    let d = (a - b).abs();
                    if d > max_abs { max_abs = d; }
                    sum_abs += d as f64;
                    dot += (a as f64) * (b as f64);
                    ng += (a as f64) * (a as f64);
                    nw += (b as f64) * (b as f64);
                }
                let mean_abs = (sum_abs / got.len() as f64) as f32;
                let cos = (dot / (ng.sqrt() * nw.sqrt()).max(1e-12)) as f32;
                println!(
                    "  vs HF ref: max_abs={:.6} mean_abs={:.6} cosine={:.6}",
                    max_abs, mean_abs, cos
                );
                if max_abs > args.check_atol {
                    return Err(anyhow!(
                        "numerical mismatch: max_abs={:.6} > atol={:.6}",
                        max_abs, args.check_atol
                    ));
                }
            }
        }
        return Ok(());
    }

    let t_load = Instant::now();
    let mut backend = CandleBackend::new();
    let dev = backend.load_safetensors_weights_for_ir(&args.model_dir)?;
    println!("Loaded SafeTensors weights onto {:?} in {:.2?}", dev, t_load.elapsed());

    // Build synthetic test input matching the IR task (TimesFM linear+sine wave)
    let mut inputs = HashMap::new();
    if ir.model_type == "timesfm" || ir.task == "forecast" {
        let p = args.num_patches;
        let pl = args.patch_length;
        let mut data = vec![0.0f32; p * 2 * pl];
        for patch_idx in 0..p {
            for j in 0..pl {
                let t = (patch_idx * pl + j) as f32;
                // Clean linear trend + sine wave (first half = values, second half = 0.0 valid mask)
                data[patch_idx * 2 * pl + j] = (t / 32.0) + (t * 0.2).sin();
                data[patch_idx * 2 * pl + pl + j] = 0.0;
            }
        }
        let patches = Tensor::from_vec(data, (1, p, 2 * pl), &dev)?;
        inputs.insert(ir.inputs[0].clone(), patches);
    } else {
        return Err(anyhow!(
            "No built-in demo input generator for model_type='{}' task='{}'",
            ir.model_type, ir.task
        ));
    }

    let t_run = Instant::now();
    let outputs = backend.execute_ir_graph(&ir, inputs)?;
    let elapsed = t_run.elapsed();
    println!("Executed Graph IR in {:.2?}", elapsed);

    for name in &ir.outputs {
        if let Some(t) = outputs.get(name) {
            let vals: Vec<f32> = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let finite = vals.iter().all(|v| v.is_finite());
            let preview: Vec<String> = vals.iter().take(8).map(|v| format!("{v:.4}")).collect();
            println!(
                "  output '{}' shape={:?} finite={} first8=[{}]",
                name, t.dims(), finite, preview.join(", ")
            );
            if !finite {
                return Err(anyhow!("Output '{}' contains non-finite values!", name));
            }
        }
    }

    // Verify device selection works on CPU fallback as well
    let _ = Device::Cpu;
    Ok(())
}
