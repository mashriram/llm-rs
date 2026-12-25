//! Time of one sparse expert layer on the CPU, by tokens per step.
//! `cargo run --release -p llm-kernel --example host_experts_bench`
use candle_core::quantized::{GgmlDType::*, QStorage, QTensor};
use candle_core::{Device, Tensor};
use llm_kernel::cpu_experts::{run, Act, Job};

fn main() -> anyhow::Result<()> {
    let (h, inner, experts, top_k) = (2048usize, 1408usize, 60usize, 4usize);
    let q = |r: usize, c: usize, dt| -> anyhow::Result<QTensor> {
        Ok(QTensor::quantize(&Tensor::randn(0f32, 0.05, (r, c), &Device::Cpu)?, dt)?)
    };
    for (gu, dn) in [(Q4K, Q5_1), (Q4_0, Q4_0), (Q8_0, Q8_0)] {
        // Every expert has bytes of its own, as in a real layer.
        let copies = |t: QTensor| -> anyhow::Result<Vec<QTensor>> {
            (0..experts)
                .map(|_| Ok(QTensor::new(QStorage::from_data(t.data()?, &Device::Cpu, t.dtype())?, t.shape().clone())?))
                .collect()
        };
        let (g, u, d) = (copies(q(inner, h, gu)?)?, copies(q(inner, h, gu)?)?, copies(q(h, inner, dn)?)?);
        let ex: Vec<_> = g.into_iter().zip(u).zip(d).map(|((g, u), d)| (g, u, d)).collect();
        for tokens in [1usize, 8, 64] {
            let x = Tensor::randn(0f32, 1.0, tokens * h, &Device::Cpu)?.to_vec1::<f32>()?;
            let step = |s: usize| -> anyhow::Result<()> {
                let mut to = vec![Vec::new(); experts];
                for t in 0..tokens {
                    for k in 0..top_k {
                        to[(s * 7 + t * 13 + k * 17) % experts].push(t as u32);
                    }
                }
                let jobs: Vec<Job> = ex
                    .iter()
                    .zip(to)
                    .filter(|(_, t)| !t.is_empty())
                    .map(|((g, u, d), t)| Job { gate: g, up: u, down: d, weights: vec![0.25; t.len()], tokens: t })
                    .collect();
                run(&jobs, &x, h, Act::Silu)?;
                Ok(())
            };
            step(0)?;
            let (t0, mut n) = (std::time::Instant::now(), 1);
            while t0.elapsed().as_secs_f32() < 1.0 {
                step(n)?;
                n += 1;
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / (n - 1) as f64;
            println!("{gu:?}/{dn:?} {tokens:>3} tokens: {ms:.3} ms per layer, {:.3} ms per token", ms / tokens as f64);
        }
    }
    Ok(())
}
