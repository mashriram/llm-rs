//! In-graph tensor parallelism (Megatron-style).
//!
//! Every rank loads only its slice of each attention/MLP projection:
//! q/k/v and gate/up are split by output rows (whole heads, whole slices of
//! the intermediate dimension), o and down by input columns. The partial
//! outputs of o/down (and of a sharded MoE block) are summed across ranks by
//! an [`Operator::AllReduce`] inserted into the graph right after them, so
//! every other activation (residual stream, norms, embeddings, lm_head) stays
//! full-width and replicated.
//!
//! The split is derived from the checkpoint's tensor roles (`scan_tensors`),
//! not from model names, and the rewritten graph is checked by a dataflow
//! pass: a sharded activation may only flow through per-head / elementwise
//! ops into a row-parallel projection. Anything else (recurrent mixers,
//! full-width q/k norms, traced ATen graphs) is rejected with an error
//! instead of producing wrong numbers.

use crate::graph::ops::{ComputeGraph, Operator};
use crate::graph::scan::scan_tensors;
use crate::types::ModelMeta;
use anyhow::{anyhow, bail, Result};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};

/// A tensor-parallel process group: `world_size` ranks that sum buffers.
///
/// `all_reduce_sum` must leave bit-identical results on every rank (sum in
/// a fixed order), so replicated activations never drift apart.
pub trait Collective: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn all_reduce_sum(&self, buf: &mut [f32]) -> Result<()>;
}

/// Which axis of a `[.., out, in]` weight a shard cuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// Output rows (column-parallel). For a 1-D bias this is its only axis.
    Out,
    /// Input columns (row-parallel).
    In,
}

/// One logical section of a dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    /// `units` equal parts (heads), of which this rank keeps `take`.
    Units { units: usize, take: Range<usize> },
    /// An intermediate (MLP) dimension, split on quantization-block
    /// boundaries so every shard keeps its storage format; see [`blocked_range`].
    Blocked { rank: usize, world: usize },
}

/// This rank's part of an intermediate dimension of length `len`: whole
/// 256-element granules (k-quant blocks) when the length allows, else
/// 32-element ones (legacy quant blocks), else single elements; split as
/// evenly as possible. Gate/up rows and down columns use the same function
/// on the same length, so they always agree.
pub fn blocked_range(len: usize, rank: usize, world: usize) -> Range<usize> {
    let g = [256usize, 32, 1]
        .into_iter()
        .find(|g| len % g == 0 && len / g >= world)
        .unwrap_or(1);
    let n = len / g;
    let (base, rem) = (n / world, n % world);
    let start = rank * base + rank.min(rem);
    let end = start + base + usize::from(rank < rem);
    start * g..end * g
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSpec {
    pub axis: Axis,
    pub segments: Vec<Segment>,
}

impl ShardSpec {
    /// Element ranges this rank keeps along an axis of length `len`.
    pub fn ranges(&self, len: usize, name: &str) -> Result<Vec<Range<usize>>> {
        let blocked = self.segments.iter().filter(|s| matches!(s, Segment::Blocked { .. })).count();
        if blocked > 0 {
            // Equal-length blocked sections (e.g. fused gate_up = [gate | up]).
            let n = self.segments.len();
            if blocked != n || len % n != 0 {
                bail!("tensor parallel: {name}: cannot split an axis of length {len} into {n} MLP sections");
            }
            let part = len / n;
            return Ok(self
                .segments
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s {
                    Segment::Blocked { rank, world } => {
                        let r = blocked_range(part, *rank, *world);
                        Some(i * part + r.start..i * part + r.end)
                    }
                    Segment::Units { .. } => None,
                })
                .collect());
        }
        let total: usize = self.segments.iter().map(|s| match s { Segment::Units { units, .. } => *units, _ => 0 }).sum();
        if total == 0 || len % total != 0 {
            bail!("tensor parallel: {name}: axis of length {len} does not split into {total} equal parts");
        }
        let unit = len / total;
        let mut off = 0;
        let mut out = Vec::with_capacity(self.segments.len());
        for s in &self.segments {
            if let Segment::Units { units, take } = s {
                out.push(off + take.start * unit..off + take.end * unit);
                off += units * unit;
            }
        }
        Ok(out)
    }
}

/// How this rank's copy of the model differs from the full checkpoint.
#[derive(Debug, Clone)]
pub struct ShardPlan {
    pub rank: usize,
    pub world: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub local_heads: usize,
    pub local_kv_heads: usize,
    specs: HashMap<String, ShardSpec>,
    /// Weights of row-parallel projections: their matmul output is partial.
    row_parallel: HashSet<String>,
    /// Weights of column-parallel projections: their output is sharded.
    column_parallel: HashSet<String>,
    /// MoE blocks have their experts sharded and need a reduce after them.
    moe_sharded: bool,
}

/// Quantization / container suffixes that hang off a linear layer's base
/// name; they all shard like `<base>.weight` once dequantized.
const QUANT_SUFFIXES: &[&str] = &[
    ".qweight", ".qzeros", ".scales", ".g_idx", ".weight_packed", ".weight_scale", ".weight_scale_2",
    ".weight_shape", ".weight_zero_point", ".biases", ".SCB", ".weight_format", ".absmax", ".quant_map",
    ".quant_state", ".nested_absmax", ".nested_quant_map",
];

/// Names normalised to `<base>.weight` for role scanning.
pub fn role_names(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = names
        .into_iter()
        .map(|n| {
            for s in QUANT_SUFFIXES {
                if let Some(base) = n.strip_suffix(s) {
                    return format!("{base}.weight");
                }
            }
            n
        })
        .collect();
    out.sort();
    out.dedup();
    out
}

impl ShardPlan {
    /// Builds the plan from the checkpoint's tensor names (HF convention or
    /// GGUF, mapped internally). Fails for architectures this split is not
    /// valid for.
    pub fn new(names: &[String], n_heads: usize, n_kv_heads: usize, rank: usize, world: usize) -> Result<Self> {
        if world < 2 {
            bail!("tensor parallel: world size must be at least 2 (got {world})");
        }
        if rank >= world {
            bail!("tensor parallel: rank {rank} out of range for world size {world}");
        }
        let (nh, nkv) = (n_heads, n_kv_heads.max(1));
        if nh == 0 || nh % world != 0 {
            bail!("tensor parallel: {nh} attention heads do not split evenly over {world} ranks");
        }
        // K/V heads: split when there are enough, otherwise replicate each
        // KV head onto the ranks whose query heads read it.
        let kv_take = if nkv % world == 0 {
            let per = nkv / world;
            rank * per..(rank + 1) * per
        } else if world % nkv == 0 {
            let h = rank * nkv / world;
            h..h + 1
        } else {
            bail!("tensor parallel: {nkv} KV heads can neither be split over nor replicated onto {world} ranks");
        };
        let per_q = nh / world;
        let q_take = rank * per_q..(rank + 1) * per_q;
        let slice = || Segment::Blocked { rank, world };
        let heads_q = || Segment::Units { units: nh, take: q_take.clone() };
        let heads_kv = || Segment::Units { units: nkv, take: kv_take.clone() };
        let out = |segments: Vec<Segment>| ShardSpec { axis: Axis::Out, segments };
        let inn = |segments: Vec<Segment>| ShardSpec { axis: Axis::In, segments };

        let groups = scan_tensors(&role_names(names.iter().cloned()))?;
        let mut plan = ShardPlan {
            rank,
            world,
            n_heads: nh,
            n_kv_heads: nkv,
            local_heads: per_q,
            local_kv_heads: kv_take.len(),
            specs: HashMap::new(),
            row_parallel: HashSet::new(),
            column_parallel: HashSet::new(),
            moe_sharded: false,
        };
        let col = |plan: &mut ShardPlan, w: &Option<String>, b: &Option<String>, spec: ShardSpec| {
            if let Some(w) = w {
                plan.specs.insert(w.clone(), spec.clone());
                plan.column_parallel.insert(w.clone());
            }
            if let Some(b) = b {
                plan.specs.insert(b.clone(), spec);
            }
        };
        let row = |plan: &mut ShardPlan, w: &Option<String>, spec: ShardSpec| {
            if let Some(w) = w {
                plan.specs.insert(w.clone(), spec);
                plan.row_parallel.insert(w.clone());
            }
        };
        for l in &groups.layers {
            let i = l.index;
            if l.ssm_in.is_some() || l.ssm_out.is_some() || l.ssm_conv1d.is_some() || l.attn_gate.is_some() {
                bail!(
                    "tensor parallel: layer {i} is a recurrent (SSM / linear-attention) mixer; \
                     sharding its state is not supported"
                );
            }
            col(&mut plan, &l.q_proj, &l.q_bias, out(vec![heads_q()]));
            col(&mut plan, &l.k_proj, &l.k_bias, out(vec![heads_kv()]));
            col(&mut plan, &l.v_proj, &l.v_bias, out(vec![heads_kv()]));
            if l.q_proj.is_none() {
                col(&mut plan, &l.attn_qkv, &l.attn_qkv_bias, out(vec![heads_q(), heads_kv(), heads_kv()]));
            }
            row(&mut plan, &l.o_proj, inn(vec![heads_q()]));
            col(&mut plan, &l.gate_proj, &l.gate_bias, out(vec![slice()]));
            col(&mut plan, &l.up_proj, &l.up_bias, out(vec![slice()]));
            col(&mut plan, &l.gate_up_proj, &l.gate_up_bias, out(vec![slice(), slice()]));
            row(&mut plan, &l.down_proj, inn(vec![slice()]));

            // MoE: every expert (and the shared expert) is an MLP whose
            // intermediate dimension is split; the router stays replicated.
            let mut moe_mlps: Vec<&(Option<String>, Option<String>, Option<String>)> =
                l.moe_experts.values().collect();
            moe_mlps.push(&l.moe_packed_experts);
            moe_mlps.push(&l.moe_shared_expert);
            for (g, u, d) in moe_mlps {
                if g.is_some() || u.is_some() || d.is_some() {
                    plan.moe_sharded = true;
                }
                for w in [g, u].into_iter().flatten() {
                    plan.specs.insert(w.clone(), out(vec![slice()]));
                }
                if let Some(d) = d {
                    plan.specs.insert(d.clone(), inn(vec![slice()]));
                }
            }
        }
        Ok(plan)
    }

    pub fn spec(&self, name: &str) -> Option<&ShardSpec> {
        self.specs.get(name)
    }

    /// Rewrites head and intermediate counts to this rank's share, so the
    /// graph builder, KV-cache sizing and per-op shape checks all see the
    /// local model.
    pub fn localize_meta(&self, meta: &mut ModelMeta) -> Result<()> {
        if meta.intermediate_dim < self.world {
            bail!("tensor parallel: intermediate size {} is smaller than {} ranks", meta.intermediate_dim, self.world);
        }
        meta.n_heads = self.local_heads;
        meta.n_kv_heads = self.local_kv_heads;
        meta.intermediate_dim = blocked_range(meta.intermediate_dim, self.rank, self.world).len();
        Ok(())
    }

    /// Elements of this rank's part of a tensor of shape `dims`.
    pub fn shard_elems(&self, name: &str, dims: &[usize]) -> Result<usize> {
        let all: usize = dims.iter().product();
        let Some(spec) = self.specs.get(name) else { return Ok(all) };
        let dim = axis_dim(spec.axis, dims.len(), name)?;
        let kept: usize = spec.ranges(dims[dim], name)?.iter().map(|r| r.len()).sum();
        Ok(all / dims[dim].max(1) * kept)
    }

    /// Slices a dense weight laid out `[.., out, in]` (or a 1-D bias).
    pub fn shard_dense(&self, name: &str, t: &Tensor) -> Result<Option<Tensor>> {
        let Some(spec) = self.specs.get(name) else { return Ok(None) };
        let dim = axis_dim(spec.axis, t.rank(), name)?;
        let ranges = spec.ranges(t.dim(dim)?, name)?;
        let parts = ranges
            .iter()
            .map(|r| t.narrow(dim, r.start, r.len()))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Some(Tensor::cat(&parts, dim)?.contiguous()?))
    }

    /// Slices a GGUF block-quantized weight in its storage format (no
    /// dequantization) and places the shard on `device`.
    pub fn shard_quantized(&self, name: &str, qt: &QTensor, device: &Device) -> Result<Option<QTensor>> {
        let Some(spec) = self.specs.get(name) else { return Ok(None) };
        let dims = qt.shape().dims().to_vec();
        let dtype = qt.dtype();
        let dim = axis_dim(spec.axis, dims.len(), name)?;
        let ranges = spec.ranges(dims[dim], name)?;
        let bs = dtype.block_size();
        if dim == dims.len() - 1 && ranges.iter().any(|r| r.start % bs != 0 || r.len() % bs != 0) {
            // The cut falls inside quantization blocks: keep this shard as
            // exact F32 values of the dequantized weight (larger, not lossy).
            println!(
                "  [tp] {name}: {dtype:?} blocks of {bs} straddle the rank boundary; this shard is stored as F32"
            );
            let full = qt.dequantize(&Device::Cpu)?;
            let parts = ranges
                .iter()
                .map(|r| full.narrow(dim, r.start, r.len()))
                .collect::<candle_core::Result<Vec<_>>>()?;
            let shard = Tensor::cat(&parts, dim)?.contiguous()?;
            return Ok(Some(QTensor::quantize_onto(&shard, GgmlDType::F32, device)?));
        }
        let data = qt.data()?;
        let bytes = slice_quantized_bytes(&data, &dims, dim, &ranges, dtype, name)?;
        let mut new_dims = dims.clone();
        new_dims[dim] = ranges.iter().map(|r| r.len()).sum();
        let storage = candle_core::quantized::QStorage::from_data(std::borrow::Cow::Owned(bytes), device, dtype)?;
        Ok(Some(QTensor::new(storage, new_dims)?))
    }

    /// Inserts the all-reduces and checks that sharded activations only
    /// reach ops that are valid on a shard. `weight_len` gives the element
    /// count of a 1-D weight (for the q/k-norm width check).
    pub fn apply_to_graph(
        &self,
        graph: &mut ComputeGraph,
        hidden_dim: usize,
        weight_len: &dyn Fn(&str) -> Option<usize>,
    ) -> Result<()> {
        let mut sharded: HashSet<String> = HashSet::new();
        // Names some op writes; anything else an op reads is a placeholder
        // (e.g. K/V of a layer that reuses another layer's cache).
        let mut produced: HashSet<String> = HashSet::new();
        let mut ops = Vec::with_capacity(graph.ops.len() + 2 * 64);
        for mut op in std::mem::take(&mut graph.ops) {
            let inputs = op.input_names();
            let touches = inputs.iter().any(|n| sharded.contains(n));
            let mut reduce_after: Option<String> = None;
            match &mut op {
                Operator::Aten { target, .. } => {
                    bail!("tensor parallel: traced ATen graphs are not supported (op {target})")
                }
                Operator::GatedDeltaNet { .. }
                | Operator::Mamba2 { .. }
                | Operator::CausalConv1d { .. }
                | Operator::GatedDeltaRule { .. }
                | Operator::LinearRecurrence { .. }
                | Operator::ScaledDotProductAttention { .. } => {
                    bail!("tensor parallel: operator {:?} cannot run on a weight shard", op_name(&op))
                }
                Operator::MatMul { input, weight, bias, output } => {
                    if self.row_parallel.contains(weight.as_str()) {
                        if !sharded.contains(input.as_str()) {
                            bail!("tensor parallel: row-parallel {weight} reads a full-width input {input}");
                        }
                        // The bias is added once, by rank 0, before the sum.
                        if self.rank != 0 {
                            *bias = None;
                        }
                        reduce_after = Some(std::mem::replace(output, format!("{output}.tp_partial")));
                    } else if touches {
                        bail!("tensor parallel: {weight} reads sharded activation {input} but is not row-parallel");
                    } else if self.column_parallel.contains(weight.as_str()) {
                        sharded.insert(output.clone());
                    }
                }
                Operator::MoE { input, output, .. } => {
                    if touches {
                        bail!("tensor parallel: MoE block reads sharded activation {input}");
                    }
                    if self.moe_sharded {
                        reduce_after = Some(std::mem::replace(output, format!("{output}.tp_partial")));
                    }
                }
                Operator::RMSNorm { weight, input, .. } if touches => {
                    // Per-head q/k norm: fine on a head shard. A norm over the
                    // whole q/k width would need a cross-rank reduction.
                    let w = weight_len(weight).ok_or_else(|| anyhow!("tensor parallel: norm weight {weight} not found"))?;
                    if w * 2 > hidden_dim {
                        bail!(
                            "tensor parallel: {weight} normalises the full q/k width ({w} elements) of {input}; \
                             only per-head q/k norms can run on a head shard"
                        );
                    }
                }
                Operator::Slice { .. }
                | Operator::ExtractQGate { .. }
                | Operator::Rope { .. }
                | Operator::RopeQ { .. }
                | Operator::RopeSkip { .. }
                | Operator::PagedAttention { .. }
                | Operator::Activation { .. }
                | Operator::GatedActivation { .. }
                | Operator::Mul { .. }
                | Operator::Scale { .. }
                    if touches =>
                {
                    let mixed = inputs
                        .iter()
                        .any(|n| produced.contains(n) && !sharded.contains(n) && !is_side_input(&op, n));
                    if mixed {
                        bail!("tensor parallel: {} mixes sharded and full-width inputs", op_name(&op));
                    }
                }
                _ if touches => {
                    bail!("tensor parallel: operator {} cannot consume a sharded activation", op_name(&op))
                }
                _ => {}
            }
            let propagate = touches
                && !matches!(&op, Operator::MatMul { .. } | Operator::MoE { .. });
            if propagate {
                sharded.extend(op.output_names());
            }
            produced.extend(op.output_names());
            if let Some(out) = &reduce_after {
                produced.insert(out.clone());
            }
            ops.push(op);
            if let Some(out) = reduce_after {
                ops.push(Operator::AllReduce { input: format!("{out}.tp_partial"), output: out });
            }
        }
        graph.ops = ops;
        Ok(())
    }
}

/// `PagedAttention` reads an optional `layer_{i}_q_gate` that need not exist.
fn is_side_input(op: &Operator, name: &str) -> bool {
    matches!(op, Operator::PagedAttention { .. }) && name.ends_with("_q_gate")
}

fn op_name(op: &Operator) -> String {
    let s = format!("{op:?}");
    s.split([' ', '{', '(']).next().unwrap_or("?").to_string()
}

fn axis_dim(axis: Axis, rank: usize, name: &str) -> Result<usize> {
    match (axis, rank) {
        (_, 0) => bail!("tensor parallel: {name} is a scalar"),
        (_, 1) => Ok(0),
        (Axis::Out, r) => Ok(r - 2),
        (Axis::In, r) => Ok(r - 1),
    }
}

/// Copies the selected ranges of `dim` out of a row-major block-quantized
/// tensor. Blocks run along the last dimension, so cutting it requires
/// block-aligned ranges.
fn slice_quantized_bytes(
    data: &[u8],
    dims: &[usize],
    dim: usize,
    ranges: &[Range<usize>],
    dtype: GgmlDType,
    name: &str,
) -> Result<Vec<u8>> {
    let (bs, ts) = (dtype.block_size(), dtype.type_size());
    let last = *dims.last().ok_or_else(|| anyhow!("tensor parallel: {name} is a scalar"))?;
    if last % bs != 0 {
        bail!("tensor parallel: {name}: row length {last} is not a multiple of the {dtype:?} block size {bs}");
    }
    let row_bytes = last / bs * ts;
    let rows: usize = dims[..dims.len() - 1].iter().product();
    if data.len() != rows * row_bytes {
        bail!("tensor parallel: {name}: {} bytes for shape {dims:?} ({dtype:?})", data.len());
    }
    let mut out = Vec::new();
    if dim == dims.len() - 1 {
        for r in ranges {
            if r.start % bs != 0 || r.len() % bs != 0 {
                bail!(
                    "tensor parallel: {name}: column shard {r:?} is not aligned to the {dtype:?} block size {bs}; \
                     use a world size that divides the layer into whole blocks"
                );
            }
        }
        out.reserve(rows * ranges.iter().map(|r| r.len()).sum::<usize>() / bs * ts);
        for row in data.chunks_exact(row_bytes) {
            for r in ranges {
                out.extend_from_slice(&row[r.start / bs * ts..r.end / bs * ts]);
            }
        }
    } else {
        // `dim` indexes rows of the [rows, last] view: elements of dims
        // after `dim` (except the last) form the inner stride.
        let inner: usize = dims[dim + 1..dims.len() - 1].iter().product::<usize>() * row_bytes;
        let outer: usize = dims[..dim].iter().product();
        let span = dims[dim] * inner;
        for o in 0..outer {
            let base = o * span;
            for r in ranges {
                out.extend_from_slice(&data[base + r.start * inner..base + r.end * inner]);
            }
        }
    }
    Ok(out)
}

/// In-process process group (threads sharing memory), for tests and for
/// running several ranks inside one process.
pub struct LocalGroup {
    world: usize,
    state: Mutex<LocalState>,
    cv: Condvar,
}

struct LocalState {
    slots: Vec<Option<Vec<f32>>>,
    result: Option<Arc<Vec<f32>>>,
    taken: usize,
    generation: u64,
    /// A rank has stopped: what the others wait for never comes.
    left: bool,
}

impl LocalGroup {
    pub fn new(world: usize) -> Arc<Self> {
        Arc::new(Self {
            world,
            state: Mutex::new(LocalState { slots: vec![None; world], result: None, taken: 0, generation: 0, left: false }),
            cv: Condvar::new(),
        })
    }

    pub fn member(self: &Arc<Self>, rank: usize) -> Arc<dyn Collective> {
        Arc::new(LocalMember { group: self.clone(), rank })
    }

    fn wait<'a>(&self, st: std::sync::MutexGuard<'a, LocalState>) -> Result<std::sync::MutexGuard<'a, LocalState>> {
        if st.left {
            bail!("tensor parallel: another rank of the group has stopped");
        }
        self.cv.wait(st).map_err(|_| anyhow!("tensor parallel: local group poisoned"))
    }
}

struct LocalMember {
    group: Arc<LocalGroup>,
    rank: usize,
}

impl Drop for LocalMember {
    fn drop(&mut self) {
        if let Ok(mut st) = self.group.state.lock() {
            st.left = true;
        }
        self.group.cv.notify_all();
    }
}

impl Collective for LocalMember {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world_size(&self) -> usize {
        self.group.world
    }
    fn all_reduce_sum(&self, buf: &mut [f32]) -> Result<()> {
        let g = &self.group;
        let mut st = g.state.lock().map_err(|_| anyhow!("tensor parallel: local group poisoned"))?;
        // Wait until the previous reduction has been fully collected.
        while st.result.is_some() {
            st = g.wait(st)?;
        }
        let gen = st.generation;
        st.slots[self.rank] = Some(buf.to_vec());
        if st.slots.iter().all(Option::is_some) {
            let mut sum = vec![0f32; buf.len()];
            for s in st.slots.iter_mut() {
                let s = s.take().ok_or_else(|| anyhow!("tensor parallel: slot vanished"))?;
                if s.len() != sum.len() {
                    bail!("tensor parallel: ranks reduced buffers of different lengths");
                }
                for (a, b) in sum.iter_mut().zip(&s) {
                    *a += *b;
                }
            }
            st.result = Some(Arc::new(sum));
            g.cv.notify_all();
        }
        while st.result.is_none() || st.generation != gen {
            st = g.wait(st)?;
        }
        let res = st.result.clone().ok_or_else(|| anyhow!("tensor parallel: result vanished"))?;
        buf.copy_from_slice(&res);
        st.taken += 1;
        if st.taken == g.world {
            st.taken = 0;
            st.result = None;
            st.generation += 1;
            g.cv.notify_all();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_resolve_to_head_ranges() -> Result<()> {
        // fused qkv: 4 q heads + 2 kv heads each, head size 3; rank 1 of 2.
        let spec = ShardSpec {
            axis: Axis::Out,
            segments: vec![
                Segment::Units { units: 4, take: 2..4 },
                Segment::Units { units: 2, take: 1..2 },
                Segment::Units { units: 2, take: 1..2 },
            ],
        };
        assert_eq!(spec.ranges(24, "qkv")?, vec![6..12, 15..18, 21..24]);
        assert!(spec.ranges(25, "qkv").is_err());
        // fused gate_up of a 4864-wide MLP (19 k-quant blocks): 10 + 9 blocks.
        let gu = |rank| ShardSpec {
            axis: Axis::Out,
            segments: vec![Segment::Blocked { rank, world: 2 }, Segment::Blocked { rank, world: 2 }],
        };
        assert_eq!(gu(0).ranges(2 * 4864, "gu")?, vec![0..2560, 4864..7424]);
        assert_eq!(gu(1).ranges(2 * 4864, "gu")?, vec![2560..4864, 7424..9728]);
        assert_eq!(blocked_range(96, 1, 2), 64..96); // 3 blocks of 32: 2 + 1
        assert_eq!(blocked_range(704, 1, 2), 352..704);
        Ok(())
    }

    #[test]
    fn quantized_slicing_matches_dense_slicing() -> Result<()> {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (8, 512), &dev)?;
        let q = QTensor::quantize(&w, GgmlDType::Q8_0)?;
        let full = q.dequantize(&dev)?;
        let bytes = q.data()?;
        // rows 2..4 and 6..8
        let rows = slice_quantized_bytes(&bytes, &[8, 512], 0, &[2..4, 6..8], GgmlDType::Q8_0, "w")?;
        let st = candle_core::quantized::QStorage::from_data(std::borrow::Cow::Owned(rows), &dev, GgmlDType::Q8_0)?;
        let got = QTensor::new(st, (4, 512))?.dequantize(&dev)?;
        let want = Tensor::cat(&[full.narrow(0, 2, 2)?, full.narrow(0, 6, 2)?], 0)?;
        assert_eq!(got.to_vec2::<f32>()?, want.to_vec2::<f32>()?);
        // columns 256..512
        let cols = slice_quantized_bytes(&bytes, &[8, 512], 1, &[256..512], GgmlDType::Q8_0, "w")?;
        let st = candle_core::quantized::QStorage::from_data(std::borrow::Cow::Owned(cols), &dev, GgmlDType::Q8_0)?;
        let got = QTensor::new(st, (8, 256))?.dequantize(&dev)?;
        assert_eq!(got.to_vec2::<f32>()?, full.narrow(1, 256, 256)?.to_vec2::<f32>()?);
        // unaligned column cut is refused
        assert!(slice_quantized_bytes(&bytes, &[8, 512], 1, &[0..16], GgmlDType::Q8_0, "w").is_err());
        Ok(())
    }

    #[test]
    fn a_rank_that_stops_does_not_keep_the_others_waiting() {
        let g = LocalGroup::new(2);
        let (a, b) = (g.member(0), g.member(1));
        let waits = std::thread::spawn(move || a.all_reduce_sum(&mut [1.0]));
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(b);
        assert!(waits.join().is_ok_and(|r| r.is_err()));
    }

    #[test]
    fn local_group_sums_in_rank_order() -> Result<()> {
        let g = LocalGroup::new(3);
        let handles: Vec<_> = (0..3)
            .map(|r| {
                let m = g.member(r);
                std::thread::spawn(move || -> Result<Vec<f32>> {
                    let mut last = vec![];
                    for step in 0..50 {
                        let mut b = vec![r as f32 + step as f32, 1.0];
                        m.all_reduce_sum(&mut b)?;
                        last = b;
                    }
                    Ok(last)
                })
            })
            .collect();
        for h in handles {
            let v = h.join().map_err(|_| anyhow!("thread panicked"))??;
            assert_eq!(v, vec![3.0 + 3.0 * 49.0, 3.0]);
        }
        Ok(())
    }
}
