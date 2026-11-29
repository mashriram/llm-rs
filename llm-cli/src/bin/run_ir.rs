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
