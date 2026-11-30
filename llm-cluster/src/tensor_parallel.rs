use std::net::SocketAddr;
use anyhow::{Result, bail};
use candle_core::Tensor;

use crate::collective::CollectiveComm;

/// Configuration for a single Tensor-Parallel serving rank.
#[derive(Debug, Clone)]
pub struct TensorParallelConfig {
    pub tp_size: usize,
    pub tp_rank: usize,
    pub device_id: usize,
    pub peers: Vec<SocketAddr>,
}

impl TensorParallelConfig {
    /// Validate a Tensor-Parallel rank configuration.
    pub fn new(tp_size: usize, tp_rank: usize, device_id: usize, peers: Vec<SocketAddr>) -> Result<Self> {
        if tp_size == 0 {
            bail!("tp_size must be >= 1");
        }
        if tp_rank >= tp_size {
            bail!("tp_rank ({tp_rank}) must be < tp_size ({tp_size})");
        }
        if tp_size > 1 && peers.len() != tp_size {
            bail!(
                "tp_peers length ({}) must equal tp_size ({tp_size}) when tp_size > 1",
                peers.len()
            );
        }
        Ok(Self { tp_size, tp_rank, device_id, peers })
    }

    pub fn is_distributed(&self) -> bool {
        self.tp_size > 1
    }
}

/// How a transformer weight tensor is sharded under Megatron-style Tensor Parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpShardKind {
    /// Shard along output dimension (dim 0): Q/K/V, gate/up projections.
    Column,
    /// Shard along input dimension (dim 1) + Ring All-Reduce after matmul: O, down projections.
    Row,
    /// Replicated on every rank: norms, embeddings, router gates, biases.
    Replicated,
}

/// Classify a transformer weight tensor name into its Megatron-LM TP sharding rule.
pub fn tp_shard_kind_for_weight(name: &str) -> TpShardKind {
    if !name.ends_with(".weight") {
        return TpShardKind::Replicated;
    }
    if name.contains("q_proj")
        || name.contains("k_proj")
        || name.contains("v_proj")
        || name.contains("gate_proj")
        || name.contains("up_proj")
        || name.contains("attn_q.")
        || name.contains("attn_k.")
        || name.contains("attn_v.")
        || name.contains("ffn_gate.")
        || name.contains("ffn_up.")
    {
        TpShardKind::Column
    } else if name.contains("o_proj")
        || name.contains("down_proj")
        || name.contains("attn_output.")
        || name.contains("ffn_down.")
    {
        TpShardKind::Row
    } else {
        TpShardKind::Replicated
    }
}

/// Perform a Row-Parallel partial output All-Reduce across all TP ranks via `CollectiveComm`.
pub async fn all_reduce_tensor(comm: &CollectiveComm, tensor: &Tensor) -> Result<Tensor> {
    let orig_dtype = tensor.dtype();
    let shape = tensor.dims().to_vec();
    let dev = tensor.device();
    let mut buf: Vec<f32> = tensor.to_dtype(candle_core::DType::F32)?.flatten_all()?.to_vec1()?;
    comm.all_reduce(&mut buf).await?;
    let out = Tensor::from_vec(buf, shape, dev)?;
    if orig_dtype == candle_core::DType::F32 {
        Ok(out)
    } else {
        Ok(out.to_dtype(orig_dtype)?)
    }
}

/// Compute the contiguous `[start, end)` index range owned by `rank` out of
/// `world_size` shards over a dimension of size `dim_size`, distributing any
/// remainder (`dim_size % world_size`) across the first `remainder` ranks
/// instead of dropping it. Every index in `0..dim_size` is assigned to
/// exactly one rank -- e.g. for `dim_size=10, world_size=3` this yields
/// shard sizes `[4, 3, 3]` rather than silently dropping index 9.
fn shard_bounds(dim_size: usize, rank: usize, world_size: usize) -> Result<(usize, usize)> {
    if world_size == 0 {
        bail!("world_size must be > 0 when computing tensor-parallel shard bounds");
    }
    let base = dim_size / world_size;
    let remainder = dim_size % world_size;
    let start = rank * base + rank.min(remainder);
    let extra = if rank < remainder { 1 } else { 0 };
    Ok((start, start + base + extra))
}

/// Slice a weight tensor for Column Parallelism (shards along output dimension).
pub fn shard_col_parallel(weight: &Tensor, rank: usize, world_size: usize) -> Result<Tensor> {
    let out_dim = weight.dim(0)?;
    let (start, end) = shard_bounds(out_dim, rank, world_size)?;
    Ok(weight.narrow(0, start, end - start)?)
}

/// Slice a weight tensor for Row Parallelism (shards along input dimension).
pub fn shard_row_parallel(weight: &Tensor, rank: usize, world_size: usize) -> Result<Tensor> {
    let in_dim = weight.dim(1)?;
    let (start, end) = shard_bounds(in_dim, rank, world_size)?;
    Ok(weight.narrow(1, start, end - start)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_bounds_covers_every_index_when_uneven() {
        // out_dim=10, world_size=3 -> sizes [4,3,3], no index dropped.
        let dim_size = 10;
        let world_size = 3;
        let mut covered = vec![false; dim_size];
        let mut total = 0usize;
        for rank in 0..world_size {
            let (start, end) = shard_bounds(dim_size, rank, world_size).unwrap();
            for i in start..end {
                assert!(!covered[i], "index {} assigned to more than one rank", i);
                covered[i] = true;
            }
            total += end - start;
        }
        assert_eq!(total, dim_size);
        assert!(covered.iter().all(|&c| c), "index 9 (or others) must not be dropped");
    }

    #[test]
    fn shard_bounds_rejects_zero_world_size() {
        assert!(shard_bounds(10, 0, 0).is_err());
    }

    #[test]
    fn shard_bounds_even_split() {
        let (start, end) = shard_bounds(12, 1, 4).unwrap();
        assert_eq!(end - start, 3);
    }

    #[test]
    fn tp_config_and_weight_classification() {
        assert_eq!(tp_shard_kind_for_weight("model.layers.0.self_attn.q_proj.weight"), TpShardKind::Column);
        assert_eq!(tp_shard_kind_for_weight("model.layers.0.mlp.gate_proj.weight"), TpShardKind::Column);
        assert_eq!(tp_shard_kind_for_weight("model.layers.0.self_attn.o_proj.weight"), TpShardKind::Row);
        assert_eq!(tp_shard_kind_for_weight("model.layers.0.mlp.down_proj.weight"), TpShardKind::Row);
        assert_eq!(tp_shard_kind_for_weight("model.layers.0.input_layernorm.weight"), TpShardKind::Replicated);
        assert!(TensorParallelConfig::new(0, 0, 0, vec![]).is_err());
        assert!(TensorParallelConfig::new(2, 2, 0, vec![]).is_err());
        assert!(TensorParallelConfig::new(2, 0, 0, vec![]).is_err());
        let p0: SocketAddr = "127.0.0.1:19100".parse().unwrap();
        let p1: SocketAddr = "127.0.0.1:19101".parse().unwrap();
        let cfg = TensorParallelConfig::new(2, 1, 1, vec![p0, p1]).unwrap();
        assert!(cfg.is_distributed());
    }

    #[tokio::test]
    async fn two_rank_column_row_parallel_mlp_matches_unsharded() -> Result<()> {
        use candle_core::Device;

        // Allocate two free loopback ports dynamically.
        let l0 = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let l1 = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let p0 = l0.local_addr()?;
        let p1 = l1.local_addr()?;
        drop(l0);
        drop(l1);
        let peers = vec![p0, p1];

        let dev = Device::Cpu;
        // x: [2, 4], w_up: [6, 4] (out=6, in=4), w_down: [4, 6] (out=4, in=6)
        let x = Tensor::arange(1f32, 9., &dev)?.reshape((2, 4))?;
        let up_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let down_vals: Vec<f32> = (0..24).map(|i| (12.0 - i as f32) * 0.08).collect();
        let w_up = Tensor::from_vec(up_vals, (6, 4), &dev)?;
        let w_down = Tensor::from_vec(down_vals, (4, 6), &dev)?;

        // Reference unsharded MLP: (relu(x @ w_up^T)) @ w_down^T
        let ref_out = x.matmul(&w_up.t()?)?.relu()?.matmul(&w_down.t()?)?;

        let run_rank = |rank: usize| {
            let x = x.clone();
            let w_up = w_up.clone();
            let w_down = w_down.clone();
            let peers = peers.clone();
            async move {
                let comm = CollectiveComm::new(rank, 2, peers)?;
                let w_up_shard = shard_col_parallel(&w_up, rank, 2)?;
                let w_down_shard = shard_row_parallel(&w_down, rank, 2)?;
                let hidden = x.matmul(&w_up_shard.t()?)?.relu()?;
                let partial = hidden.matmul(&w_down_shard.t()?)?;
                all_reduce_tensor(&comm, &partial).await
            }
        };

        let (out0, out1) = tokio::try_join!(run_rank(0), run_rank(1))?;
        let diff0 = (out0 - &ref_out)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let diff1 = (out1 - &ref_out)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff0 < 1e-4, "rank 0 mismatch: {diff0}");
        assert!(diff1 < 1e-4, "rank 1 mismatch: {diff1}");
        Ok(())
    }
}
