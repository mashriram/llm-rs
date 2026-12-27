//! A real model split over two ranks that talk over TCP.

#[path = "../../llm-core/tests/common/mod.rs"]
mod common;

use anyhow::{anyhow, bail, Result};
use candle_core::{Device, Tensor};
use common::{write_model, Shape};
use llm_cluster::collective::{Control, TcpGroup};
use llm_cluster::tp_backend::{run_worker, TpLeader};
use llm_core::adapter::AdapterMix;
use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::types::{BatchInput, ModelMeta};
use std::collections::HashMap;
use std::net::{SocketAddr, TcpListener};
use std::path::Path;
use std::time::{Duration, Instant};

fn load(dir: &Path, group: Option<std::sync::Arc<TcpGroup>>) -> Result<(Box<dyn LlmBackend>, ModelMeta)> {
    let mut b = CandleBackend::new();
    if let Some(g) = group {
        b.set_tensor_parallel(g);
    }
    let meta = b.load_weights(dir)?;
    Ok((Box::new(b), meta))
}

fn logits(b: &dyn LlmBackend, adapter: AdapterMix) -> Result<Vec<f32>> {
    let out = b.forward_pass(&BatchInput {
        seq_ids: vec![1],
        token_ids: vec![3, 17, 5, 42, 8],
        cu_seqlens: vec![0, 5],
        block_tables: vec![vec![0]],
        is_prefill: vec![true],
        media: vec![],
        need_logits: vec![true],
        sampling: vec![],
        penalty_tokens: vec![],
        guesses: Vec::new(),
        adapters: vec![adapter],
    });
    b.clear_sequence(1);
    out?.logits.and_then(|l| l.into_iter().next()).ok_or_else(|| anyhow!("no logits"))
}

/// The rows after a token and three guesses, and the row after the first two of
/// these are kept and another token follows; `at_once` or token by token.
fn guessed(b: &dyn LlmBackend, adapter: &AdapterMix, at_once: bool) -> Result<Vec<f32>> {
    let step = |tokens: &[u32], guesses: usize| -> Result<Vec<f32>> {
        let out = b.forward_pass(&BatchInput {
            seq_ids: vec![2],
            token_ids: tokens.to_vec(),
            cu_seqlens: vec![0, tokens.len() as u32],
            block_tables: vec![vec![1]],
            is_prefill: vec![tokens.len() > 1],
            media: vec![],
            need_logits: vec![true],
            sampling: vec![],
            penalty_tokens: vec![],
            adapters: vec![adapter.clone()],
            guesses: vec![guesses],
        })?;
        assert_eq!(out.next_tokens.len(), guesses + 1);
        Ok(out.logits.unwrap_or_default().concat())
    };
    step(&[3, 17, 5], 0)?;
    let mut rows = Vec::new();
    if at_once {
        rows.extend(step(&[42, 8, 9, 10], 3)?);
    } else {
        for t in [42, 8, 9, 10] {
            rows.extend(step(&[t], 0)?);
        }
    }
    b.rewind(2, 5)?;
    rows.extend(step(&[77], 0)?);
    b.clear_sequence(2);
    Ok(rows)
}

/// Up to the rounding of a GPU, which computes in BF16. This test is about
/// ranks that fail; `llm-core/tests/tp_tests.rs` checks the math closely.
fn close(a: &[f32], b: &[f32]) -> bool {
    let scale = b.iter().fold(1f32, |m, x| m.max(x.abs()));
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 4e-2 * scale)
}

/// A DoRA adapter for the first layer's `down_proj`, `width` wide.
fn write_dora(dir: &Path, width: usize) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("adapter_config.json"), r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true}"#)?;
    let key = "base_model.model.model.layers.0.mlp.down_proj";
    let t = |shape: &[usize], v: f32| Tensor::full(v, shape, &Device::Cpu);
    let tensors = HashMap::from([
        (format!("{key}.lora_A.weight"), t(&[2, width], 0.1)?),
        (format!("{key}.lora_B.weight"), t(&[64, 2], 0.2)?),
        (format!("{key}.lora_magnitude_vector"), t(&[64], 1.5)?),
    ]);
    candle_core::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))?;
    Ok(())
}

#[test]
fn an_adapter_that_one_rank_refuses_leaves_the_group_working() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("llm_tcp_tp_{}", std::process::id()));
    // Rank 0 holds 64 of the 96 columns of `down_proj`, rank 1 the other 32.
    let shape = Shape {
        hidden: 64, heads: 4, kv_heads: 2, head_dim: 16, inter: 96, layers: 2, vocab: 128,
        fused: false, qkv_bias: false, qk_norm: false,
    };
    write_model(&dir, &shape)?;
    let (alone, _) = load(&dir, None)?;
    let want = logits(alone.as_ref(), AdapterMix::default())?;

    let ls: Vec<TcpListener> = (0..2).map(|_| TcpListener::bind("127.0.0.1:0")).collect::<std::io::Result<_>>()?;
    let peers: Vec<SocketAddr> = ls.iter().map(|l| l.local_addr()).collect::<std::io::Result<_>>()?;
    drop(ls);
    let (peers1, dir1) = (peers.clone(), dir.clone());
    let worker = std::thread::spawn(move || -> Result<()> {
        let (group, control) = TcpGroup::connect(1, &peers1, "")?;
        let Control::Worker(control) = control else { bail!("rank 1 is no worker") };
        run_worker(load(&dir1, Some(group.clone())), group, control)
    });
    let (group, control) = TcpGroup::connect(0, &peers, "")?;
    let Control::Leader(workers) = control else { bail!("rank 0 does not lead") };
    let (backend, meta) = load(&dir, Some(group.clone()))?;
    let leader = TpLeader::new(backend, &meta, group, workers)?;
    assert!(close(&logits(&leader, AdapterMix::default())?, &want));

    // 64 columns are cut into 32 + 32: only rank 0 refuses. 128 into 64 + 64:
    // only rank 1. The other rank waits for it in DoRA's sum of the norms.
    for (id, width) in [(1, 64), (2, 128)] {
        let bad = dir.join(format!("bad{width}"));
        write_dora(&bad, width)?;
        let t = Instant::now();
        let e = leader.load_adapter(id, &bad).err().ok_or_else(|| anyhow!("width {width} accepted"))?;
        assert!(format!("{e:#}").contains("do not fit the layer"), "{e:#}");
        assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
        assert!(leader.check_adapters(&AdapterMix::one(id)).is_err(), "half an adapter stayed loaded");
        assert_eq!(leader.failure(), None);
        assert!(close(&logits(&leader, AdapterMix::default())?, &want));
    }
    assert!(leader.load_adapter(3, &dir.join("missing")).is_err());

    let good = dir.join("good");
    write_dora(&good, 96)?;
    leader.load_adapter(4, &good)?;
    alone.load_adapter(4, &good)?;
    let adapted = logits(alone.as_ref(), AdapterMix::one(4))?;
    assert!(!close(&adapted, &want), "the adapter has no effect");
    assert!(close(&logits(&leader, AdapterMix::one(4))?, &adapted));

    for mix in [AdapterMix::default(), AdapterMix::one(4)] {
        let want = guessed(alone.as_ref(), &mix, false)?;
        assert_eq!(want.len(), 5 * 128);
        assert!(close(&guessed(alone.as_ref(), &mix, true)?, &want));
        assert!(close(&guessed(&leader, &mix, true)?, &want));
    }

    drop(leader);
    worker.join().map_err(|_| anyhow!("worker panicked"))??;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
