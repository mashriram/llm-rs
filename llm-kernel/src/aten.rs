//! Executor for PyTorch core-ATen operations (`Operator::Aten`).
//!
//! Graphs come from `scripts/export_aten_ir.py`, which traces the ORIGINAL
//! Hugging Face implementation with `torch.export` and decomposes it to the
//! core ATen opset. Implementing that opset once on candle makes any exported
//! architecture run on CUDA / Metal / CPU with no per-model code.
//!
//! Semantics follow PyTorch: negative dims, implicit type promotion in
//! binary ops, `[start, end)` slicing with clamped bounds. An op that is not
//! implemented is a hard error naming the op - never a silent skip.

use std::collections::{BTreeMap, HashMap};

use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Device, Tensor, D};
use serde::{Deserialize, Serialize};

mod serde_f64_nonfinite {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        if v.is_nan() {
            s.serialize_str("nan")
        } else if *v == f64::INFINITY {
            s.serialize_str("inf")
        } else if *v == f64::NEG_INFINITY {
            s.serialize_str("-inf")
        } else {
            s.serialize_f64(*v)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum NumOrStr {
            Num(f64),
            Str(String),
        }
        match NumOrStr::deserialize(d)? {
            NumOrStr::Num(x) => Ok(x),
            NumOrStr::Str(s) => match s.as_str() {
                "inf" | "Infinity" | "+inf" | "+Infinity" => Ok(f64::INFINITY),
                "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
                "nan" | "NaN" => Ok(f64::NAN),
                other => Err(serde::de::Error::custom(format!("invalid float string `{other}`"))),
            },
        }
    }
}

/// A typed ATen call argument.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", content = "v")]
pub enum AtenArg {
    /// An activation produced earlier in the graph (or a graph input).
    Act(String),
    /// A parameter/buffer/constant stored with the graph's weights.
    Weight(String),
    Acts(Vec<AtenArg>),
    OptActs(Vec<Option<AtenArg>>),
    Int(i64),
    Ints(Vec<i64>),
    /// `[a, b]`: `a * sequence length + b`.
    SymInt([i64; 2]),
    /// A list of those.
    SymInts(Vec<[i64; 2]>),
    Float(#[serde(with = "serde_f64_nonfinite")] f64),
    Floats(Vec<f64>),
    Bool(bool),
    Bools(Vec<bool>),
    Dtype(String),
    Str(String),
    None,
}

impl AtenArg {
    pub fn collect_acts(&self, out: &mut Vec<String>) {
        match self {
            AtenArg::Act(n) => out.push(n.clone()),
            AtenArg::Acts(v) => v.iter().for_each(|a| a.collect_acts(out)),
            AtenArg::OptActs(v) => v.iter().flatten().for_each(|a| a.collect_acts(out)),
            _ => {}
        }
    }
}

/// A resolved argument value.
#[allow(dead_code)]
#[derive(Clone, Debug)]
enum V {
    T(Tensor),
    Ts(Vec<Tensor>),
    OptTs(Vec<Option<Tensor>>),
    I(i64),
    Is(Vec<i64>),
    F(f64),
    Fs(Vec<f64>),
    B(bool),
    Bs(Vec<bool>),
    Dt(DType),
    S(String),
    N,
}

fn dtype_from(s: &str) -> Result<DType> {
    Ok(match s {
        "float32" | "float" => DType::F32,
        "float16" | "half" => DType::F16,
        "bfloat16" => DType::BF16,
        "float64" | "double" => DType::F64,
        "int64" | "long" | "int32" | "int" | "int16" | "int8" => DType::I64,
        "uint8" | "bool" => DType::U8,
        other => bail!("aten: unsupported dtype `{other}`"),
    })
}

struct Call<'a> {
    target: &'a str,
    args: Vec<V>,
    kwargs: HashMap<&'a str, V>,
}

/// `t` on `device`. Nothing is copied for an empty tensor, as a GPU driver
/// refuses that.
pub fn moved(t: &Tensor, device: &Device) -> Result<Tensor> {
    Ok(if t.elem_count() == 0 {
        Tensor::zeros(t.dims(), t.dtype(), device)?
    } else {
        t.to_device(device)?
    })
}

/// `data` as a tensor on `device`, also when there is none of it.
fn made<D: candle_core::WithDType>(data: Vec<D>, n: usize, device: &Device) -> Result<Tensor> {
    moved(&Tensor::from_vec(data, n, &Device::Cpu)?, device)
}

impl<'a> Call<'a> {
    fn tensors(&mut self) -> Vec<&mut Tensor> {
        let mut all = Vec::new();
        for v in self.args.iter_mut().chain(self.kwargs.values_mut()) {
            match v {
                V::T(t) => all.push(t),
                V::Ts(ts) => all.extend(ts),
                V::OptTs(ts) => all.extend(ts.iter_mut().flatten()),
                _ => {}
            }
        }
        all
    }

    /// A GPU refuses to start a kernel over no elements, so a call with an
    /// empty input is computed on the CPU. Returns the device its results
    /// belong on, if the inputs were moved.
    fn leave_gpu_if_empty(&mut self) -> Result<Option<Device>> {
        // Joining on nothing is no work: an empty part is left out.
        if self.target.starts_with("aten.cat.") {
            if let Some(V::Ts(ts)) = self.args.first_mut() {
                if ts.iter().any(|t| t.elem_count() > 0) {
                    ts.retain(|t| t.elem_count() > 0);
                }
            }
        }
        let mut all = self.tensors();
        let Some(home) = all.iter().map(|t| t.device()).find(|d| !d.is_cpu()).cloned() else {
            return Ok(None);
        };
        if all.iter().all(|t| t.elem_count() > 0) {
            return Ok(None);
        }
        for t in &mut all {
            **t = moved(t, &Device::Cpu)?;
        }
        Ok(Some(home))
    }

    fn get(&self, i: usize, name: &str) -> Option<&V> {
        self.args.get(i).or_else(|| self.kwargs.get(name)).filter(|v| !matches!(v, V::N))
    }
    fn t(&self, i: usize, name: &str) -> Result<Tensor> {
        match self.get(i, name) {
            Some(V::T(t)) => Ok(t.clone()),
            other => Err(anyhow!("{}: arg {i} `{name}` expected tensor, got {other:?}", self.target)),
        }
    }
    fn opt_t(&self, i: usize, name: &str) -> Result<Option<Tensor>> {
        match self.get(i, name) {
            None => Ok(None),
            Some(V::T(t)) => Ok(Some(t.clone())),
            other => Err(anyhow!("{}: arg {i} `{name}` expected tensor, got {other:?}", self.target)),
        }
    }
    fn i(&self, i: usize, name: &str, default: Option<i64>) -> Result<i64> {
        match self.get(i, name) {
            Some(V::I(v)) => Ok(*v),
            Some(V::B(b)) => Ok(*b as i64),
            Some(V::T(t)) if t.elem_count() == 1 => {
                Ok(t.to_dtype(DType::I64)?.flatten_all()?.to_vec1::<i64>()?[0])
            }
            None => default.ok_or_else(|| anyhow!("{}: missing int arg {i} `{name}`", self.target)),
            other => Err(anyhow!("{}: arg {i} `{name}` expected int, got {other:?}", self.target)),
        }
    }
    fn opt_i(&self, i: usize, name: &str) -> Result<Option<i64>> {
        match self.get(i, name) {
            None => Ok(None),
            _ => Ok(Some(self.i(i, name, None)?)),
        }
    }
    fn f(&self, i: usize, name: &str, default: Option<f64>) -> Result<f64> {
        match self.get(i, name) {
            Some(V::F(v)) => Ok(*v),
            Some(V::I(v)) => Ok(*v as f64),
            Some(V::B(b)) => Ok(*b as i64 as f64),
            None => default.ok_or_else(|| anyhow!("{}: missing float arg {i} `{name}`", self.target)),
            other => Err(anyhow!("{}: arg {i} `{name}` expected number, got {other:?}", self.target)),
        }
    }
    fn b(&self, i: usize, name: &str, default: bool) -> Result<bool> {
        match self.get(i, name) {
            Some(V::B(b)) => Ok(*b),
            Some(V::I(v)) => Ok(*v != 0),
            None => Ok(default),
            other => Err(anyhow!("{}: arg {i} `{name}` expected bool, got {other:?}", self.target)),
        }
    }
    fn is(&self, i: usize, name: &str) -> Result<Vec<i64>> {
        match self.get(i, name) {
            Some(V::Is(v)) => Ok(v.clone()),
            Some(V::I(v)) => Ok(vec![*v]),
            Some(V::Ts(ts)) => ts
                .iter()
                .map(|t| {
                    if t.elem_count() != 1 {
                        bail!("{}: arg {i} `{name}` expected scalar tensor, got {:?}", self.target, t.dims());
                    }
                    Ok(t.to_dtype(DType::I64)?.flatten_all()?.to_vec1::<i64>()?[0])
                })
                .collect(),
            None => Ok(Vec::new()),
            other => Err(anyhow!("{}: arg {i} `{name}` expected int list, got {other:?}", self.target)),
        }
    }
    fn ts(&self, i: usize, name: &str) -> Result<Vec<Tensor>> {
        match self.get(i, name) {
            Some(V::Ts(v)) => Ok(v.clone()),
            Some(V::T(t)) => Ok(vec![t.clone()]),
            other => Err(anyhow!("{}: arg {i} `{name}` expected tensor list, got {other:?}", self.target)),
        }
    }
    fn dtype(&self, name: &str) -> Option<DType> {
        match self.kwargs.get(name) {
            Some(V::Dt(d)) => Some(*d),
            _ => None,
        }
    }
    /// A tensor or scalar operand (binary ops accept either).
    fn operand(&self, i: usize, name: &str) -> Result<V> {
        self.get(i, name).cloned().ok_or_else(|| anyhow!("{}: missing operand {i}", self.target))
    }
}

fn norm_dim(d: i64, rank: usize) -> Result<usize> {
    let r = rank.max(1) as i64;
    let d = if d < 0 { d + r } else { d };
    if d < 0 || d >= r {
        bail!("aten: dim {d} out of range for rank {rank}");
    }
    Ok(d as usize)
}

fn is_float(d: DType) -> bool {
    matches!(d, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
}

/// PyTorch result dtype for a binary op between two tensors.
fn promote(a: DType, b: DType) -> DType {
    if a == b {
        return a;
    }
    match (is_float(a), is_float(b)) {
        (true, false) => a,
        (false, true) => b,
        (false, false) => DType::I64,
        (true, true) => {
            if a == DType::F64 || b == DType::F64 {
                DType::F64
            } else {
                DType::F32
            }
        }
    }
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0usize; n];
    for i in 0..n {
        let da = if i < n - a.len() { 1 } else { a[i - (n - a.len())] };
        let db = if i < n - b.len() { 1 } else { b[i - (n - b.len())] };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            bail!("aten: cannot broadcast shapes {a:?} and {b:?}");
        }
    }
    Ok(out)
}

/// Sentinel integer emitted by `scripts/export_aten_ir.py text` for the dynamic
/// sequence-length dimension (`input_ids.dim(1)`), resolved at runtime with zero GPU sync.
pub const SYM_SEQ_LEN: i64 = -1000001;

fn scalar_like(v: f64, like: &Tensor) -> Result<Tensor> {
    if matches!(like.device(), Device::Cuda(_)) && is_float(like.dtype()) {
        // Pure on-GPU scalar creation (zero H2D copy, 100% CUDA-graph capture-safe).
        return Ok(Tensor::ones((), DType::F32, like.device())?
            .affine(v, 0.0)?
            .to_dtype(like.dtype())?);
    }
    Ok(Tensor::new(&[v], &Device::Cpu)?.to_dtype(like.dtype())?.to_device(like.device())?.reshape(())?)
}

/// Binary op with PyTorch broadcasting + promotion. Scalars adopt the tensor's
/// dtype unless the tensor is integral and the scalar fractional.
fn binary(a: V, b: V, f: impl Fn(&Tensor, &Tensor) -> candle_core::Result<Tensor>) -> Result<Tensor> {
    let (x, y) = match (a, b) {
        (V::T(x), V::T(y)) => {
            let dt = promote(x.dtype(), y.dtype());
            let x = if x.dtype() == dt { x } else { x.to_dtype(dt)? };
            let y = if y.dtype() == dt { y } else { y.to_dtype(dt)? };
            (x, y)
        }
        (V::T(x), s) => {
            let v = scalar_val(&s)?;
            let x = if !is_float(x.dtype()) && v.fract() != 0.0 { x.to_dtype(DType::F32)? } else { x };
            let y = scalar_like(v, &x)?;
            (x, y)
        }
        (s, V::T(y)) => {
            let v = scalar_val(&s)?;
            let y = if !is_float(y.dtype()) && v.fract() != 0.0 { y.to_dtype(DType::F32)? } else { y };
            let x = scalar_like(v, &y)?;
            (x, y)
        }
        (a, b) => bail!("aten: binary op on two scalars {a:?} {b:?}"),
    };
    Ok(f(&x, &y)?)
}

fn scalar_val(v: &V) -> Result<f64> {
    match v {
        V::I(i) => Ok(*i as f64),
        V::F(f) => Ok(*f),
        V::B(b) => Ok(*b as i64 as f64),
        other => bail!("aten: expected scalar, got {other:?}"),
    }
}

fn shape_from(sizes: &[i64], numel: usize) -> Result<Vec<usize>> {
    let known: i64 = sizes.iter().filter(|&&s| s != -1).product();
    let mut out = Vec::with_capacity(sizes.len());
    for &s in sizes {
        if s == -1 {
            if known == 0 {
                bail!("aten: cannot infer -1 dim with zero-sized shape");
            }
            out.push(numel / known as usize);
        } else {
            out.push(s as usize);
        }
    }
    Ok(out)
}

fn compare(c: &Call, f: impl Fn(&Tensor, &Tensor) -> candle_core::Result<Tensor>) -> Result<Tensor> {
    binary(c.operand(0, "self")?, c.operand(1, "other")?, f)
}

fn reduce_dims(x: &Tensor, dims: &[i64]) -> Result<Vec<usize>> {
    if dims.is_empty() {
        return Ok((0..x.rank()).collect());
    }
    dims.iter().map(|&d| norm_dim(d, x.rank())).collect()
}

/// The longest row candle's CUDA sort takes: it holds the row, padded to a
/// power of two, in the 48 KB a block of threads shares.
const CUDA_SORT_ROW: usize = 8192;

/// Sorts the last dimension: values and where they were. Equal values stay in
/// their order on every device, so that `topk` picks the same ones everywhere.
/// The CPU's sort does that; candle's on CUDA and Metal do not. Metal's also
/// needs a thread per value of a row and has about 1024, and there is no F64 to
/// break ties with: rows are sorted by the CPU, which shares the memory.
fn sort_rows(x: &Tensor, descending: bool) -> Result<(Tensor, Tensor)> {
    if x.device().is_cpu() {
        return Ok(x.sort_last_dim(!descending)?);
    }
    let n = x.dim(D::Minus1)?;
    if x.device().is_metal() || n > CUDA_SORT_ROW || !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16) {
        let (values, at) = x.to_device(&Device::Cpu)?.sort_last_dim(!descending)?;
        return Ok((values.to_device(x.device())?, at.to_device(x.device())?));
    }
    // The place breaks ties: it moves a value by far less than the distance to
    // the next F32 (2^-24 of it, 1e-45 at zero), but by more than F64 rounds.
    let wide = x.to_dtype(DType::F64)?.clamp(-1e39, 1e39)?;
    let place = Tensor::arange(0u32, n as u32, x.device())?.to_dtype(DType::F64)?;
    let by = ((wide.abs()? * 2f64.powi(-44))? + 1e-60)?.broadcast_mul(&place)?;
    let keys = if descending { (wide - by)? } else { (wide + by)? };
    let at = keys.contiguous()?.arg_sort_last_dim(!descending)?;
    Ok((x.gather(&at, D::Minus1)?, at))
}

/// `index_select` that also takes a selection of nothing, which a GPU refuses
/// to start a kernel for.
fn pick(x: &Tensor, idx: &Tensor, dim: usize) -> Result<Tensor> {
    let mut shape = x.dims().to_vec();
    shape[dim] = idx.elem_count();
    if shape.contains(&0) {
        return Ok(Tensor::zeros(shape, x.dtype(), x.device())?);
    }
    if x.elem_count() == 0 {
        bail!("aten: {} entries picked out of an empty dimension", idx.elem_count());
    }
    Ok(x.contiguous()?.index_select(idx, dim)?)
}

fn slice(x: &Tensor, dim: usize, start: Option<i64>, end: Option<i64>, step: i64) -> Result<Tensor> {
    let n = x.dim(dim)? as i64;
    let fix = |v: i64| if v < 0 { (v + n).max(0) } else { v.min(n) };
    let s = fix(start.unwrap_or(0));
    let e = fix(end.unwrap_or(n)).max(s);
    if step == 1 {
        return Ok(x.narrow(dim, s as usize, (e - s) as usize)?);
    }
    let idx: Vec<i64> = (s..e).step_by(step as usize).collect();
    let idx = moved(&Tensor::new(idx.as_slice(), &Device::Cpu)?, x.device())?;
    pick(x, &idx, dim)
}

/// Where integer index tensors for the leading dimensions of `x` point in it,
/// counted in entries of the remaining ones: the places, the shape they
/// broadcast to, and the number of entries.
fn linear_index(x: &Tensor, used: &[(usize, Tensor)]) -> Result<(Tensor, Vec<usize>, usize)> {
    let mut shape: Vec<usize> = Vec::new();
    for (_, t) in used {
        shape = broadcast_shape(&shape, t.dims())?;
    }
    let n = shape.iter().product::<usize>();
    let mut places = vec![0i64; n];
    let mut stride = 1i64;
    for (dim, (_, t)) in used.iter().enumerate().rev() {
        let size = x.dim(dim)? as i64;
        let at: Vec<i64> = t.broadcast_as(shape.as_slice())?.to_dtype(DType::I64)?.flatten_all()?.to_vec1()?;
        for (place, i) in places.iter_mut().zip(at) {
            if i < -size || i >= size {
                bail!("aten: index {i} is out of range for a dimension of {size}");
            }
            *place += (if i < 0 { i + size } else { i }) * stride;
        }
        stride *= size;
    }
    if stride > i64::from(u32::MAX) {
        bail!("aten: {stride} rows to index are more than {}", u32::MAX);
    }
    let places: Vec<u32> = places.into_iter().map(|p| p as u32).collect();
    Ok((made(places, n, x.device())?, shape, stride as usize))
}

/// Each row of `x` `[S, in]` through its own matrix of `weight` `[E, out, in]`
/// (`[E, in, out]` when `transposed`), chosen by `experts` `[S]`.
fn expert_linear(x: &Tensor, weight: &Tensor, experts: &Tensor, transposed: bool) -> Result<Tensor> {
    let (rows, _) = x.dims2()?;
    let (n_experts, d1, d2) = weight.dims3()?;
    let dtype = promote(x.dtype(), weight.dtype());
    let x = x.to_dtype(dtype)?.contiguous()?;
    let ids: Vec<i64> = experts.flatten_all()?.to_dtype(DType::I64)?.to_vec1()?;
    if ids.len() != rows || ids.iter().any(|&e| e < 0 || e as usize >= n_experts) {
        bail!("expert_linear: {} expert ids for {rows} rows and {n_experts} experts", ids.len());
    }
    if rows == 0 {
        return Ok(Tensor::zeros((0, if transposed { d2 } else { d1 }), dtype, x.device())?);
    }
    // Rows of one expert next to each other, and back afterwards.
    let mut order: Vec<u32> = (0..rows as u32).collect();
    order.sort_by_key(|&r| ids[r as usize]);
    let mut back = vec![0u32; rows];
    for (at, &r) in order.iter().enumerate() {
        back[r as usize] = at as u32;
    }
    let sorted = pick(&x, &made(order.clone(), rows, x.device())?, 0)?;
    let mut out = Vec::new();
    let mut at = 0;
    while at < rows {
        let e = ids[order[at] as usize];
        let len = order[at..].iter().take_while(|&&r| ids[r as usize] == e).count();
        let w = weight.narrow(0, e as usize, 1)?.squeeze(0)?.to_dtype(dtype)?;
        let w = if transposed { w } else { w.t()? };
        out.push(sorted.narrow(0, at, len)?.matmul(&w.contiguous()?)?);
        at += len;
    }
    Ok(Tensor::cat(&out, 0)?.index_select(&made(back, rows, x.device())?, 0)?)
}

/// Whether `cos` and `sin` hold one angle per token and dimension of `x`
/// `[B, T, H, D]`, the second half of the dimensions repeating the first.
fn rope_angles_fit(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<bool> {
    let (b, t, _, d) = x.dims4()?;
    Ok(d % 2 == 0 && one_row_per_token(cos, b, t, d) && one_row_per_token(sin, b, t, d))
}

/// The first half of the dimensions of `angles`, as candle's `rope_thd` takes it.
fn rope_angle(x: &Tensor, angles: &Tensor) -> Result<Tensor> {
    let (b, t, _, d) = x.dims4()?;
    let half = angles.narrow(D::Minus1, 0, d / 2)?.reshape((b, t, d / 2))?;
    let half = if b == 1 { half.squeeze(0)? } else { half };
    Ok(half.to_dtype(x.dtype())?.contiguous()?)
}

fn full(shape: &[usize], v: f64, dtype: DType, dev: &Device) -> Result<Tensor> {
    // The number is cast on the CPU: Metal has no F64.
    let one = Tensor::new(v, &Device::Cpu)?.to_dtype(dtype)?;
    if shape.contains(&0) {
        return Ok(Tensor::zeros(shape, dtype, dev)?);
    }
    Ok(one.to_device(dev)?.broadcast_as(shape)?.force_contiguous()?)
}

fn as_u8(x: Tensor) -> Result<Tensor> {
    Ok(if x.dtype() == DType::U8 { x } else { x.ne(0.0)? })
}

/// `ln(1 + x)` of F32, exact also where `1 + x` would drop the digits of `x`.
fn ln_1p(x: &Tensor) -> Result<Tensor> {
    let series = (x * ((x * ((x * ((x * -0.25)? + 1.0 / 3.0)?)? - 0.5)?)? + 1.0)?)?;
    Ok(x.abs()?.lt(1e-2)?.where_cond(&series, &x.affine(1.0, 1.0)?.log()?)?)
}

/// Execute one ATen op, writing its result(s) into `tensors`.
#[allow(clippy::too_many_arguments)]
pub fn execute<FW>(
    target: &str,
    args: &[AtenArg],
    kwargs: &BTreeMap<String, AtenArg>,
    outputs: &[String],
    tensors: &mut HashMap<String, Tensor>,
    device: &Device,
    sym_seq_len: usize,
    mut get_weight: FW,
) -> Result<()>
where
    FW: FnMut(&str) -> Result<Tensor>,
{
    let sym_seq_len = sym_seq_len as i64;
    fn resolve<FW: FnMut(&str) -> Result<Tensor>>(
        a: &AtenArg,
        tensors: &HashMap<String, Tensor>,
        sym_seq_len: i64,
        gw: &mut FW,
    ) -> Result<V> {
        Ok(match a {
            AtenArg::Act(n) => V::T(tensors.get(n).cloned().ok_or_else(|| anyhow!("aten: activation `{n}` not found"))?),
            AtenArg::Weight(n) => V::T(gw(n)?),
            AtenArg::Acts(v) => V::Ts(
                v.iter()
                    .map(|x| match resolve(x, tensors, sym_seq_len, gw)? {
                        V::T(t) => Ok(t),
                        o => Err(anyhow!("aten: tensor list holds {o:?}")),
                    })
                    .collect::<Result<_>>()?,
            ),
            AtenArg::OptActs(v) => V::OptTs(
                v.iter()
                    .map(|x| match x {
                        None => Ok(None),
                        Some(x) => match resolve(x, tensors, sym_seq_len, gw)? {
                            V::T(t) => Ok(Some(t)),
                            o => Err(anyhow!("aten: tensor list holds {o:?}")),
                        },
                    })
                    .collect::<Result<_>>()?,
            ),
            AtenArg::Int(i) => V::I(if *i == SYM_SEQ_LEN { sym_seq_len } else { *i }),
            AtenArg::Ints(v) => V::Is(
                v.iter()
                    .map(|&x| if x == SYM_SEQ_LEN { sym_seq_len } else { x })
                    .collect(),
            ),
            AtenArg::SymInt([a, b]) => V::I(a * sym_seq_len + b),
            AtenArg::SymInts(v) => V::Is(v.iter().map(|[a, b]| a * sym_seq_len + b).collect()),
            AtenArg::Float(f) => V::F(*f),
            AtenArg::Floats(v) => V::Fs(v.clone()),
            AtenArg::Bool(b) => V::B(*b),
            AtenArg::Bools(v) => V::Bs(v.clone()),
            AtenArg::Dtype(s) => V::Dt(dtype_from(s)?),
            AtenArg::Str(s) => V::S(s.clone()),
            AtenArg::None => V::N,
        })
    }
    let mut c = Call {
        target,
        args: args
            .iter()
            .map(|a| resolve(a, tensors, sym_seq_len, &mut get_weight))
            .collect::<Result<_>>()?,
        kwargs: kwargs
            .iter()
            .map(|(k, a)| Ok((k.as_str(), resolve(a, tensors, sym_seq_len, &mut get_weight)?)))
            .collect::<Result<_>>()?,
    };
    let home = c.leave_gpu_if_empty()?;
    let device = if home.is_some() { &Device::Cpu } else { device };
    let put = |t: Tensor| match &home {
        Some(home) => moved(&t, home),
        None => Ok(t),
    };
    if target == "llm.expert_linear.default" {
        let y = expert_linear(&c.t(0, "x")?, &c.t(1, "weight")?, &c.t(2, "experts")?, c.b(3, "transposed", false)?)?;
        let out = outputs.first().ok_or_else(|| anyhow!("{target}: no output"))?;
        tensors.insert(out.clone(), put(y)?);
        return Ok(());
    }
    // Complex numbers are pairs in the last dimension.
    if target == "llm.polar.default" || target == "llm.complex_mul.default" {
        let (a, b) = (c.t(0, "self")?, c.t(1, "other")?);
        let (re, im) = if target == "llm.polar.default" {
            (a.broadcast_mul(&b.cos()?)?, a.broadcast_mul(&b.sin()?)?)
        } else {
            let dt = promote(a.dtype(), b.dtype());
            let part = |t: &Tensor, i: usize| t.narrow(D::Minus1, i, 1)?.squeeze(D::Minus1)?.to_dtype(dt);
            let ((ar, ai), (br, bi)) = ((part(&a, 0)?, part(&a, 1)?), (part(&b, 0)?, part(&b, 1)?));
            ((ar.broadcast_mul(&br)? - ai.broadcast_mul(&bi)?)?, (ar.broadcast_mul(&bi)? + ai.broadcast_mul(&br)?)?)
        };
        let out = outputs.first().ok_or_else(|| anyhow!("{target}: no output"))?;
        tensors.insert(out.clone(), put(Tensor::stack(&[re, im], D::Minus1)?)?);
        return Ok(());
    }
    let op = target.strip_prefix("aten.").unwrap_or(target);
    let (name, overload) = op.split_once('.').unwrap_or((op, "default"));

    let single = |t: Tensor| -> Vec<Tensor> { vec![t] };
    let res: Vec<Tensor> = match name {
        // ---- views / shape ------------------------------------------------
        "view" | "_unsafe_view" | "reshape" | "view_copy" => {
            let x = c.t(0, "self")?;
            let shape = shape_from(&c.is(1, "size")?, x.elem_count())?;
            single(x.contiguous()?.reshape(shape)?)
        }
        "permute" | "permute_copy" => {
            let x = c.t(0, "self")?;
            let dims = c.is(1, "dims")?.iter().map(|&d| norm_dim(d, x.rank())).collect::<Result<Vec<_>>>()?;
            single(x.permute(dims)?)
        }
        "transpose" => {
            let x = c.t(0, "self")?;
            let (a, b) = (norm_dim(c.i(1, "dim0", None)?, x.rank())?, norm_dim(c.i(2, "dim1", None)?, x.rank())?);
            single(x.transpose(a, b)?)
        }
        "t" => single(c.t(0, "self")?.t()?),
        "expand" | "expand_copy" => {
            let x = c.t(0, "self")?;
            let sizes = c.is(1, "size")?;
            let off = sizes.len() - x.rank();
            let shape: Vec<usize> = sizes
                .iter()
                .enumerate()
                .map(|(i, &s)| if s == -1 { x.dims()[i - off] } else { s as usize })
                .collect();
            single(x.broadcast_as(shape)?)
        }
        "clone" | "alias" | "lift_fresh_copy" | "detach" | "contiguous" | "alias_copy" => single(c.t(0, "self")?.contiguous()?),
        "_to_copy" | "to" => {
            let x = c.t(0, "self")?;
            match c.dtype("dtype") {
                Some(dt) if dt != x.dtype() => single(x.to_dtype(dt)?),
                _ => single(x.copy()?),
            }
        }
        "unsqueeze" | "unsqueeze_copy" => {
            let x = c.t(0, "self")?;
            let d = c.i(1, "dim", None)?;
            let d = if d < 0 { (d + x.rank() as i64 + 1) as usize } else { d as usize };
            single(x.unsqueeze(d)?)
        }
        "squeeze" | "squeeze_copy" => {
            let x = c.t(0, "self")?;
            let dims: Vec<usize> = match overload {
                "default" => (0..x.rank()).filter(|&d| x.dims()[d] == 1).collect(),
                _ => c.is(1, "dim")?.iter().map(|&d| norm_dim(d, x.rank())).collect::<Result<_>>()?,
            };
            let shape: Vec<usize> = x
                .dims()
                .iter()
                .enumerate()
                .filter(|(i, &s)| !(dims.contains(i) && s == 1))
                .map(|(_, &s)| s)
                .collect();
            single(x.reshape(shape)?)
        }
        "slice" | "slice_copy" => {
            let x = c.t(0, "self")?;
            let dim = norm_dim(c.i(1, "dim", Some(0))?, x.rank())?;
            single(slice(&x, dim, c.opt_i(2, "start")?, c.opt_i(3, "end")?, c.i(4, "step", Some(1))?)?)
        }
        "slice_scatter" => {
            // out = self with self[dim][start:end:step] = src
            let x = c.t(0, "self")?;
            let src = c.t(1, "src")?;
            let dim = norm_dim(c.i(2, "dim", Some(0))?, x.rank())?;
            let n = x.dim(dim)? as i64;
            let fix = |v: i64| if v < 0 { (v + n).max(0) } else { v.min(n) };
            let s = fix(c.opt_i(3, "start")?.unwrap_or(0)) as usize;
            let e = (fix(c.opt_i(4, "end")?.unwrap_or(n)) as usize).max(s);
            let step = c.i(5, "step", Some(1))?;
            let src = src.to_dtype(x.dtype())?;
            if step == 1 {
                let mut parts = Vec::with_capacity(3);
                if s > 0 {
                    parts.push(x.narrow(dim, 0, s)?);
                }
                parts.push(src);
                if (e as i64) < n {
                    parts.push(x.narrow(dim, e, n as usize - e)?);
                }
                single(Tensor::cat(&parts, dim)?)
            } else if src.elem_count() == 0 {
                single(x)
            } else {
                let idx: Vec<u32> = (s..e).step_by(step as usize).map(|i| i as u32).collect();
                let idx = moved(&Tensor::new(idx.as_slice(), &Device::Cpu)?, x.device())?;
                let mut shape = vec![1usize; x.rank()];
                shape[dim] = idx.dim(0)?;
                let idx_b = idx.reshape(shape)?.broadcast_as(src.shape())?.contiguous()?;
                single(x.contiguous()?.scatter(&idx_b, &src.contiguous()?, dim)?)
            }
        }
        "select" | "select_copy" => {
            let x = c.t(0, "self")?;
            let dim = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            let n = x.dim(dim)? as i64;
            let i = c.i(2, "index", None)?;
            let i = if i < 0 { i + n } else { i };
            single(x.narrow(dim, i as usize, 1)?.squeeze(dim)?)
        }
        "cat" | "concat" => {
            let xs = c.ts(0, "tensors")?;
            let rank = xs.iter().map(|t| t.rank()).max().unwrap_or(1);
            let dim = norm_dim(c.i(1, "dim", Some(0))?, rank)?;
            let dt = xs.iter().fold(xs[0].dtype(), |a, t| promote(a, t.dtype()));
            let xs: Vec<Tensor> = xs.into_iter().filter(|t| t.elem_count() > 0 || t.rank() == rank).map(|t| t.to_dtype(dt)).collect::<candle_core::Result<_>>()?;
            single(Tensor::cat(&xs, dim)?)
        }
        "stack" => {
            let xs = c.ts(0, "tensors")?;
            let dim = c.i(1, "dim", Some(0))?;
            let dim = if dim < 0 { (dim + xs[0].rank() as i64 + 1) as usize } else { dim as usize };
            single(Tensor::stack(&xs, dim)?)
        }
        "split_with_sizes" | "split_with_sizes_copy" | "split" => {
            let x = c.t(0, "self")?;
            let dim = norm_dim(c.i(2, "dim", Some(0))?, x.rank())?;
            let n = x.dim(dim)?;
            let sizes: Vec<usize> = match c.get(1, "split_sizes").or_else(|| c.get(1, "split_size")) {
                Some(V::Is(v)) => v.iter().map(|&s| s as usize).collect(),
                Some(V::Ts(ts)) => ts
                    .iter()
                    .map(|t| {
                        let v = t.to_device(&Device::Cpu)?.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?[0];
                        Ok(v.round() as usize)
                    })
                    .collect::<Result<Vec<_>>>()?,
                Some(V::I(s)) => {
                    let s = *s as usize;
                    (0..n).step_by(s).map(|o| s.min(n - o)).collect()
                }
                other => bail!("{target}: bad split sizes {other:?}"),
            };
            let mut off = 0;
            let mut out = Vec::new();
            for s in sizes {
                out.push(x.narrow(dim, off, s)?);
                off += s;
            }
            out
        }
        "unbind" => {
            let x = c.t(0, "self")?;
            let dim = norm_dim(c.i(1, "dim", Some(0))?, x.rank())?;
            (0..x.dim(dim)?).map(|i| x.narrow(dim, i, 1)?.squeeze(dim)).collect::<candle_core::Result<_>>()?
        }
        "constant_pad_nd" => {
            let mut x = c.t(0, "self")?;
            let pad = c.is(1, "pad")?;
            let v = c.f(2, "value", Some(0.0))?;
            for (k, pair) in pad.chunks(2).enumerate() {
                let dim = x.rank() - 1 - k;
                let (lo, hi) = (pair[0], pair.get(1).copied().unwrap_or(0));
                if lo < 0 || hi < 0 {
                    bail!("{target}: negative padding unsupported");
                }
                let mut parts = Vec::new();
                let mut shape = x.dims().to_vec();
                if lo > 0 {
                    shape[dim] = lo as usize;
                    parts.push(full(&shape, v, x.dtype(), x.device())?);
                }
                parts.push(x.clone());
                if hi > 0 {
                    shape[dim] = hi as usize;
                    parts.push(full(&shape, v, x.dtype(), x.device())?);
                }
                x = Tensor::cat(&parts, dim)?;
            }
            single(x)
        }

        // ---- matmul / conv -------------------------------------------------
        "mm" | "bmm" | "matmul" => {
            let (a, b) = (c.t(0, "self")?, c.t(1, "mat2").or_else(|_| c.t(1, "other"))?);
            let dt = promote(a.dtype(), b.dtype());
            single(a.to_dtype(dt)?.contiguous()?.broadcast_matmul(&b.to_dtype(dt)?.contiguous()?)?)
        }
        "addmm" => {
            let (bias, a, b) = (c.t(0, "self")?, c.t(1, "mat1")?, c.t(2, "mat2")?);
            let (beta, alpha) = (c.f(3, "beta", Some(1.0))?, c.f(4, "alpha", Some(1.0))?);
            let dt = promote(promote(a.dtype(), b.dtype()), bias.dtype());
            let mut y = a.to_dtype(dt)?.contiguous()?.matmul(&b.to_dtype(dt)?.contiguous()?)?;
            if alpha != 1.0 {
                y = (y * alpha)?;
            }
            let bias = bias.to_dtype(dt)?;
            let bias = if beta != 1.0 { (bias * beta)? } else { bias };
            single(y.broadcast_add(&bias)?)
        }
        "convolution" => {
            let (x, w) = (c.t(0, "input")?, c.t(1, "weight")?);
            let b = c.opt_t(2, "bias")?;
            let (stride, padding, dilation) = (c.is(3, "stride")?, c.is(4, "padding")?, c.is(5, "dilation")?);
            if c.b(6, "transposed", false)? {
                bail!("{target}: transposed convolution not implemented");
            }
            let groups = c.i(8, "groups", Some(1))? as usize;
            let dt = promote(x.dtype(), w.dtype());
            let (x, w) = (x.to_dtype(dt)?, w.to_dtype(dt)?);
            let first = |v: &[i64], d: usize| v.first().map(|&s| s as usize).unwrap_or(d);
            let y = match x.rank() {
                4 => {
                    if stride.windows(2).any(|p| p[0] != p[1]) || padding.windows(2).any(|p| p[0] != p[1]) {
                        bail!("{target}: anisotropic stride/padding not implemented");
                    }
                    x.conv2d(&w, first(&padding, 0), first(&stride, 1), first(&dilation, 1), groups)?
                }
                3 => x.conv1d(&w, first(&padding, 0), first(&stride, 1), first(&dilation, 1), groups)?,
                r => bail!("{target}: rank-{r} convolution not implemented"),
            };
            let y = match b {
                Some(b) => {
                    let mut shape = vec![1usize; y.rank()];
                    shape[1] = b.elem_count();
                    y.broadcast_add(&b.to_dtype(dt)?.reshape(shape)?)?
                }
                None => y,
            };
            single(y)
        }

        // ---- elementwise ---------------------------------------------------
        "add" | "sub" => {
            let alpha = c.f(2, "alpha", Some(1.0))?;
            let rhs = match c.operand(1, "other")? {
                V::T(t) if alpha != 1.0 => V::T((t * alpha)?),
                V::T(t) => V::T(t),
                s => V::F(scalar_val(&s)? * alpha),
            };
            let lhs = c.operand(0, "self")?;
            single(if name == "add" { binary(lhs, rhs, |a, b| a.broadcast_add(b))? } else { binary(lhs, rhs, |a, b| a.broadcast_sub(b))? })
        }
        "rsub" => {
            let alpha = c.f(2, "alpha", Some(1.0))?;
            let x = c.t(0, "self")?;
            let x = if alpha != 1.0 { (x * alpha)? } else { x };
            single(binary(c.operand(1, "other")?, V::T(x), |a, b| a.broadcast_sub(b))?)
        }
        "mul" => single(binary(c.operand(0, "self")?, c.operand(1, "other")?, |a, b| a.broadcast_mul(b))?),
        "div" => {
            let lhs = match c.operand(0, "self")? {
                V::T(t) if !is_float(t.dtype()) => V::T(t.to_dtype(DType::F32)?),
                v => v,
            };
            let q = binary(lhs, c.operand(1, "other")?, |a, b| a.broadcast_div(b))?;
            let mode = match c.kwargs.get("rounding_mode").or(c.args.get(2)) {
                Some(V::S(s)) => Some(s.clone()),
                _ => None,
            };
            single(match mode.as_deref() {
                Some("floor") => q.floor()?,
                Some("trunc") => {
                    let sign = q.sign()?;
                    (q.abs()?.floor()? * sign)?
                }
                _ => q,
            })
        }
        "remainder" | "fmod" => {
            let a = c.operand(0, "self")?;
            let b = c.operand(1, "other")?;
            let q = binary(a.clone(), b.clone(), |x, y| x.broadcast_div(y)?.floor())?;
            let prod = binary(V::T(q), b, |x, y| x.broadcast_mul(y))?;
            single(binary(a, V::T(prod), |x, y| x.broadcast_sub(y))?)
        }
        "floor_divide" => single(binary(c.operand(0, "self")?, c.operand(1, "other")?, |a, b| a.broadcast_div(b)?.floor())?),
        "pow" => match (c.operand(0, "self")?, c.operand(1, "exponent")?) {
            (V::T(x), V::T(e)) => single(binary(V::T(x), V::T(e), |a, b| a.broadcast_pow(b))?),
            (V::T(x), e) => {
                let e = scalar_val(&e)?;
                let x = if is_float(x.dtype()) { x } else { x.to_dtype(DType::F32)? };
                single(if e == 2.0 { x.sqr()? } else if e == 0.5 { x.sqrt()? } else if e == -0.5 { x.sqrt()?.recip()? } else { x.powf(e)? })
            }
            (s, V::T(e)) => single((scalar_like(scalar_val(&s)?, &e)?.broadcast_as(e.shape())?.log()? * &e)?.exp()?),
            (a, b) => bail!("{target}: scalar ** scalar {a:?} {b:?}"),
        },
        "maximum" | "minimum" => {
            let f = name == "maximum";
            single(binary(c.operand(0, "self")?, c.operand(1, "other")?, move |a, b| if f { a.broadcast_maximum(b) } else { a.broadcast_minimum(b) })?)
        }
        "neg" => single(c.t(0, "self")?.neg()?),
        "abs" => single(c.t(0, "self")?.abs()?),
        "exp" => single(c.t(0, "self")?.exp()?),
        "log" => single(c.t(0, "self")?.log()?),
        "log1p" => {
            let x = c.t(0, "self")?;
            single(ln_1p(&x.to_dtype(DType::F32)?)?.to_dtype(if is_float(x.dtype()) { x.dtype() } else { DType::F32 })?)
        }
        "expm1" => {
            let x = c.t(0, "self")?;
            let y = x.to_dtype(DType::F32)?;
            let series = (&y * ((&y * ((&y * ((&y * (1.0 / 24.0))? + 1.0 / 6.0)?)? + 0.5)?)? + 1.0)?)?;
            let y = y.abs()?.lt(1e-2)?.where_cond(&series, &y.exp()?.affine(1.0, -1.0)?)?;
            single(y.to_dtype(if is_float(x.dtype()) { x.dtype() } else { DType::F32 })?)
        }
        "softplus" => {
            // max(x, 0) + ln(1 + exp(-|x|)): exact far below and above zero.
            let x = c.t(0, "self")?;
            let beta = match c.get(1, "beta") {
                Some(v) => scalar_val(v)?,
                None => 1.0,
            };
            let y = (x.to_dtype(DType::F32)? * beta)?;
            let y = ((y.relu()? + ln_1p(&y.abs()?.neg()?.exp()?)?)? / beta)?;
            single(y.to_dtype(x.dtype())?)
        }
        "sqrt" => single(c.t(0, "self")?.sqrt()?),
        "rsqrt" => single(c.t(0, "self")?.sqrt()?.recip()?),
        "reciprocal" => single(c.t(0, "self")?.recip()?),
        "sin" => single(c.t(0, "self")?.sin()?),
        "cos" => single(c.t(0, "self")?.cos()?),
        "tanh" => single(c.t(0, "self")?.tanh()?),
        "erf" => single(c.t(0, "self")?.erf()?),
        "floor" => single(c.t(0, "self")?.floor()?),
        "ceil" => single(c.t(0, "self")?.ceil()?),
        "round" => single(c.t(0, "self")?.round()?),
        "sign" => single(c.t(0, "self")?.sign()?),
        "sigmoid" => single(candle_nn::ops::sigmoid(&c.t(0, "self")?)?),
        "silu" => single(c.t(0, "self")?.silu()?),
        "relu" => single(c.t(0, "self")?.relu()?),
        "gelu" => {
            let x = c.t(0, "self")?;
            let approx = match c.kwargs.get("approximate").or(c.args.get(1)) {
                Some(V::S(s)) => s.clone(),
                _ => "none".into(),
            };
            single(if approx == "tanh" { x.gelu()? } else { x.gelu_erf()? })
        }
        "clamp" | "clamp_min" | "clamp_max" => {
            let mut x = c.t(0, "self")?;
            let (lo, hi) = match name {
                "clamp_min" => (c.get(1, "min").cloned(), None),
                "clamp_max" => (None, c.get(1, "max").cloned()),
                _ => (c.get(1, "min").cloned(), c.get(2, "max").cloned()),
            };
            if let Some(lo) = lo {
                x = binary(V::T(x), lo, |a, b| a.broadcast_maximum(b))?;
            }
            if let Some(hi) = hi {
                x = binary(V::T(x), hi, |a, b| a.broadcast_minimum(b))?;
            }
            single(x)
        }
        "where" => {
            let cond = as_u8(c.t(0, "condition")?)?;
            let a = c.operand(1, "self")?;
            let b = c.operand(2, "other")?;
            let like = match (&a, &b) {
                (V::T(t), _) | (_, V::T(t)) => t.clone(),
                _ => bail!("{target}: both branches scalar"),
            };
            let to_t = |v: V| -> Result<Tensor> {
                match v {
                    V::T(t) => Ok(t),
                    s => scalar_like(scalar_val(&s)?, &like),
                }
            };
            let (a, b) = (to_t(a)?, to_t(b)?);
            let dt = promote(a.dtype(), b.dtype());
            let shape = cond.shape().broadcast_shape_binary_op(a.shape(), "where")?;
            let shape = shape.broadcast_shape_binary_op(b.shape(), "where")?;
            single(cond.broadcast_as(&shape)?.where_cond(&a.to_dtype(dt)?.broadcast_as(&shape)?, &b.to_dtype(dt)?.broadcast_as(&shape)?)?)
        }
        "masked_fill" => {
            let x = c.t(0, "self")?;
            let mask = as_u8(c.t(1, "mask")?)?;
            let v = match c.operand(2, "value")? {
                V::T(t) => t.to_dtype(x.dtype())?,
                s => scalar_like(scalar_val(&s)?, &x)?,
            };
            let shape = x.shape().broadcast_shape_binary_op(mask.shape(), "masked_fill")?;
            single(mask.broadcast_as(&shape)?.where_cond(&v.broadcast_as(&shape)?, &x.broadcast_as(&shape)?)?)
        }
        "eq" => single(compare(&c, |a, b| a.broadcast_eq(b))?),
        "ne" => single(compare(&c, |a, b| a.broadcast_ne(b))?),
        "lt" => single(compare(&c, |a, b| a.broadcast_lt(b))?),
        "le" => single(compare(&c, |a, b| a.broadcast_le(b))?),
        "gt" => single(compare(&c, |a, b| a.broadcast_gt(b))?),
        "ge" => single(compare(&c, |a, b| a.broadcast_ge(b))?),
        "logical_not" | "bitwise_not" => single(as_u8(c.t(0, "self")?)?.eq(0u8)?),
        "logical_and" | "bitwise_and" => single((as_u8(c.t(0, "self")?)?.broadcast_mul(&as_u8(c.t(1, "other")?)?))?),
        "logical_or" | "bitwise_or" => {
            let s = (as_u8(c.t(0, "self")?)?.to_dtype(DType::F32)?.broadcast_add(&as_u8(c.t(1, "other")?)?.to_dtype(DType::F32)?))?;
            single(s.ne(0.0)?)
        }

        // ---- reductions ----------------------------------------------------
        "mean" | "sum" | "amax" | "amin" | "prod" => {
            let x = c.t(0, "self")?;
            let dims = reduce_dims(&x, &c.is(1, "dim")?)?;
            let keep = c.b(2, "keepdim", false)?;
            let x = match c.dtype("dtype") {
                Some(dt) => x.to_dtype(dt)?,
                None if name == "mean" && !is_float(x.dtype()) => x.to_dtype(DType::F32)?,
                None if name == "sum" && !is_float(x.dtype()) => x.to_dtype(DType::I64)?,
                None => x,
            };
            let mut y = x.clone();
            let mut sorted = dims.clone();
            sorted.sort_unstable();
            for &d in sorted.iter().rev() {
                y = match name {
                    "mean" => y.mean_keepdim(d)?,
                    "sum" => y.sum_keepdim(d)?,
                    "amax" => y.max_keepdim(d)?,
                    "amin" => y.min_keepdim(d)?,
                    _ => bail!("{target}: prod not implemented"),
                };
            }
            if !keep {
                let shape: Vec<usize> = y.dims().iter().enumerate().filter(|(i, _)| !sorted.contains(i)).map(|(_, &s)| s).collect();
                y = y.reshape(shape)?;
            }
            single(y)
        }
        "var" => {
            let x = c.t(0, "self")?;
            let dims = reduce_dims(&x, &c.is(1, "dim")?)?;
            let correction = c.f(2, "correction", Some(1.0))?;
            let keep = c.b(3, "keepdim", false)?;
            let mut mean = x.clone();
            let mut n = 1usize;
            for &d in &dims {
                mean = mean.mean_keepdim(d)?;
                n *= x.dim(d)?;
            }
            let mut sq = x.broadcast_sub(&mean)?.sqr()?;
            for &d in &dims {
                sq = sq.sum_keepdim(d)?;
            }
            let mut y = (sq / (n as f64 - correction))?;
            if !keep {
                let shape: Vec<usize> = y.dims().iter().enumerate().filter(|(i, _)| !dims.contains(i)).map(|(_, &s)| s).collect();
                y = y.reshape(shape)?;
            }
            single(y)
        }
        "max" | "min" if overload == "dim" => {
            let x = c.t(0, "self")?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            let keep = c.b(2, "keepdim", false)?;
            let (v, i) = if name == "max" { (x.max_keepdim(d)?, x.argmax_keepdim(d)?) } else { (x.min_keepdim(d)?, x.argmin_keepdim(d)?) };
            let (v, i) = if keep { (v, i) } else { (v.squeeze(d)?, i.squeeze(d)?) };
            vec![v, i.to_dtype(DType::I64)?]
        }
        "argmax" | "argmin" => {
            let x = c.t(0, "self")?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            let keep = c.b(2, "keepdim", false)?;
            let i = if name == "argmax" { x.argmax_keepdim(d)? } else { x.argmin_keepdim(d)? };
            single(if keep { i } else { i.squeeze(d)? }.to_dtype(DType::I64)?)
        }
        "cumsum" => {
            let x = c.t(0, "self")?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            if x.dtype().is_float() {
                single(x.cumsum(d)?)
            } else {
                // Counts, as i64 like torch; candle sums floats only.
                single(x.to_dtype(DType::F32)?.cumsum(d)?.to_dtype(DType::I64)?)
            }
        }
        "_softmax" | "softmax" | "_log_softmax" | "log_softmax" => {
            let x = c.t(0, "self")?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            let xf = x.to_dtype(DType::F32)?;
            let max = xf.max_keepdim(d)?;
            let e = xf.broadcast_sub(&max)?;
            let y = if name.contains("log") {
                let lse = e.exp()?.sum_keepdim(d)?.log()?;
                e.broadcast_sub(&lse)?
            } else {
                let ex = e.exp()?;
                ex.broadcast_div(&ex.sum_keepdim(d)?)?
            };
            single(y.to_dtype(x.dtype())?)
        }
        "native_layer_norm" => {
            let x = c.t(0, "input")?;
            let nshape = c.is(1, "normalized_shape")?;
            let (w, b) = (c.opt_t(2, "weight")?, c.opt_t(3, "bias")?);
            let eps = c.f(4, "eps", Some(1e-5))?;
            let k = nshape.len();
            let xf = x.to_dtype(DType::F32)?;
            let lead: Vec<usize> = x.dims()[..x.rank() - k].to_vec();
            let flat = xf.reshape((lead.iter().product::<usize>(), ()))?;
            let mean = flat.mean_keepdim(D::Minus1)?;
            let cen = flat.broadcast_sub(&mean)?;
            let rstd = (cen.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?.recip()?;
            let mut y = cen.broadcast_mul(&rstd)?.reshape(x.shape())?;
            if let Some(w) = w {
                y = y.broadcast_mul(&w.to_dtype(DType::F32)?)?;
            }
            if let Some(b) = b {
                y = y.broadcast_add(&b.to_dtype(DType::F32)?)?;
            }
            let mut stat_shape = lead.clone();
            stat_shape.extend(std::iter::repeat(1).take(k));
            vec![y.to_dtype(x.dtype())?, mean.reshape(stat_shape.clone())?, rstd.reshape(stat_shape)?]
        }

        // ---- indexing ------------------------------------------------------
        "embedding" => {
            let (w, idx) = (c.t(0, "weight")?, c.t(1, "indices")?);
            let flat = idx.flatten_all()?.to_dtype(DType::U32)?;
            let mut shape = idx.dims().to_vec();
            shape.push(w.dim(1)?);
            single(pick(&w, &flat, 0)?.reshape(shape)?)
        }
        "index_select" => {
            let x = c.t(0, "self")?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            single(pick(&x, &c.t(2, "index")?.to_dtype(DType::U32)?.contiguous()?, d)?)
        }
        "index" => {
            let x = c.t(0, "self")?.contiguous()?;
            let idx = match c.get(1, "indices") {
                Some(V::OptTs(v)) => v.clone(),
                Some(V::Ts(v)) => v.iter().cloned().map(Some).collect(),
                other => bail!("{target}: bad indices {other:?}"),
            };
            let used: Vec<(usize, Tensor)> = idx.into_iter().enumerate().filter_map(|(i, t)| t.map(|t| (i, t))).collect();
            if used.is_empty() {
                single(x)
            } else if used.len() == 1 && used[0].1.dtype() == DType::U8 {
                // Boolean mask indexing on dims d .. d + mask.rank()
                let (d, mask) = &used[0];
                let m_rank = mask.rank();
                if *d != 0 {
                    bail!("{target}: boolean-mask indexing only implemented starting at dim 0 (got dim {d})");
                }
                let mask_vals: Vec<u8> = mask.flatten_all()?.to_vec1()?;
                let nonzero: Vec<u32> = mask_vals
                    .iter()
                    .enumerate()
                    .filter_map(|(pos, &v)| if v != 0 { Some(pos as u32) } else { None })
                    .collect();
                let n_keep = nonzero.len();
                let tail = &x.dims()[m_rank..];
                let mut flat_shape = vec![mask_vals.len()];
                flat_shape.extend_from_slice(tail);
                let x_flat = x.reshape(flat_shape)?;
                let mut out_shape = vec![n_keep];
                out_shape.extend_from_slice(tail);
                if n_keep == 0 {
                    single(full(&out_shape, 0.0, x.dtype(), x.device())?)
                } else {
                    let sel = made(nonzero, n_keep, x.device())?;
                    single(x_flat.index_select(&sel, 0)?.reshape(out_shape)?)
                }
            } else if used.len() == 1 {
                let (d, ix) = &used[0];
                let dim_sz = x.dim(*d)? as i64;
                let ix_i64 = ix.flatten_all()?.to_dtype(DType::I64)?;
                let ix_vals: Vec<i64> = ix_i64.to_vec1()?;
                let flat_u32: Vec<u32> = ix_vals
                    .into_iter()
                    .map(|v| (if v < 0 { v + dim_sz } else { v }) as u32)
                    .collect();
                let flat = made(flat_u32, ix.elem_count(), x.device())?;
                let picked = pick(&x, &flat, *d)?;
                let mut shape: Vec<usize> = x.dims()[..*d].to_vec();
                shape.extend_from_slice(ix.dims());
                shape.extend_from_slice(&x.dims()[*d + 1..]);
                single(picked.reshape(shape)?)
            } else {
                // Multi-tensor integer advanced indexing: verify contiguous dims starting at 0
                let k = used.len();
                if used.iter().enumerate().any(|(i, (d, t))| *d != i || t.dtype() == DType::U8) {
                    bail!("{target}: multi-tensor indexing requires contiguous integer tensors from dim 0");
                }
                let (flat_idx, bcast_shape, stride) = linear_index(&x, &used)?;
                let tail = &x.dims()[k..];
                let mut flat_x_shape = vec![stride];
                flat_x_shape.extend_from_slice(tail);
                let picked = pick(&x.reshape(flat_x_shape)?, &flat_idx, 0)?;
                let mut out_shape = bcast_shape;
                out_shape.extend_from_slice(tail);
                single(picked.reshape(out_shape)?)
            }
        }
        "index_put" => {
            let x = c.t(0, "self")?.contiguous()?;
            let used: Vec<(usize, Tensor)> = match c.get(1, "indices") {
                Some(V::OptTs(v)) => v.iter().cloned().enumerate().filter_map(|(i, t)| t.map(|t| (i, t))).collect(),
                Some(V::Ts(v)) => v.iter().cloned().enumerate().collect(),
                other => bail!("{target}: bad indices {other:?}"),
            };
            let values = c.t(2, "values")?.to_dtype(x.dtype())?;
            let add = c.b(3, "accumulate", false)?;
            if used.iter().enumerate().any(|(i, (d, _))| *d != i) || used.is_empty() {
                bail!("{target}: only indices of the leading dimensions are implemented");
            }
            if used.len() == 1 && used[0].1.dtype() == DType::U8 {
                if values.elem_count() != 1 || add {
                    bail!("{target}: a boolean mask takes one value for all its places");
                }
                let mut mask = used[0].1.clone();
                while mask.rank() < x.rank() {
                    mask = mask.unsqueeze(mask.rank())?;
                }
                single(mask.broadcast_as(x.dims())?.where_cond(&values.reshape(())?.broadcast_as(x.dims())?, &x)?)
            } else if used.iter().any(|(_, t)| t.dtype() == DType::U8) {
                bail!("{target}: boolean and integer indices together are not implemented");
            } else {
                let (at, mut shape, rows) = linear_index(&x, &used)?;
                let tail = &x.dims()[used.len()..];
                shape.extend_from_slice(tail);
                let width = tail.iter().product::<usize>();
                let n = at.elem_count();
                let values = values.broadcast_as(shape)?.reshape((n, width))?;
                let at = at.unsqueeze(1)?.broadcast_as((n, width))?.contiguous()?;
                let flat = x.reshape((rows, width))?;
                let y = if add { flat.scatter_add(&at, &values, 0)? } else { flat.scatter(&at, &values, 0)? };
                single(y.reshape(x.dims())?)
            }
        }
        "scatter" | "scatter_add" => {
            let x = c.t(0, "self")?.contiguous()?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            let at = c.t(2, "index")?.to_dtype(DType::U32)?.contiguous()?;
            let src = match c.get(3, "src").or_else(|| c.get(3, "value")) {
                Some(V::T(t)) if t.rank() == at.rank() => {
                    let mut t = t.to_dtype(x.dtype())?;
                    for (dim, &n) in at.dims().iter().enumerate() {
                        t = t.narrow(dim, 0, n)?;
                    }
                    t.contiguous()?
                }
                Some(v @ (V::I(_) | V::F(_) | V::B(_))) => full(at.dims(), scalar_val(v)?, x.dtype(), x.device())?,
                other => bail!("{target}: bad source {other:?}"),
            };
            if c.kwargs.contains_key("reduce") {
                bail!("{target}: `reduce` is not implemented");
            }
            // Backends scatter into floats only.
            let dt = if is_float(x.dtype()) { x.dtype() } else { DType::F32 };
            let (xf, src) = (x.to_dtype(dt)?, src.to_dtype(dt)?);
            let y = if name == "scatter" { xf.scatter(&at, &src, d)? } else { xf.scatter_add(&at, &src, d)? };
            single(y.to_dtype(x.dtype())?)
        }
        "topk" | "sort" => {
            let x = c.t(0, "self")?;
            let topk = name == "topk";
            let d = norm_dim(c.i(if topk { 2 } else { 1 }, "dim", Some(-1))?, x.rank())?;
            let descending = if topk { c.b(3, "largest", true)? } else { c.b(2, "descending", false)? };
            let last = x.rank() - 1;
            let (values, at) = sort_rows(&x.transpose(d, last)?.contiguous()?, descending)?;
            let k = if topk { c.i(1, "k", None)? as usize } else { x.dim(d)? };
            let back = |t: Tensor| -> Result<Tensor> { Ok(t.narrow(last, 0, k)?.transpose(d, last)?.contiguous()?) };
            vec![back(values)?, back(at)?.to_dtype(DType::I64)?]
        }
        "repeat" => {
            let x = c.t(0, "self")?;
            let times: Vec<usize> = c.is(1, "repeats")?.iter().map(|&n| n as usize).collect();
            single(x.repeat(times)?)
        }
        "gather" => {
            let x = c.t(0, "self")?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            single(x.gather(&c.t(2, "index")?.to_dtype(DType::U32)?.contiguous()?, d)?)
        }

        // ---- factories -----------------------------------------------------
        "full" | "zeros" | "ones" | "empty" | "new_zeros" | "new_ones" | "new_full" | "new_empty" | "empty_strided" => {
            let (shape_i, like): (usize, Option<Tensor>) = if name.starts_with("new_") { (1, Some(c.t(0, "self")?)) } else { (0, None) };
            let shape: Vec<usize> = c.is(shape_i, "size")?.iter().map(|&s| s as usize).collect();
            let v = match name {
                "full" | "new_full" => c.f(shape_i + 1, "fill_value", None)?,
                "ones" | "new_ones" => 1.0,
                _ => 0.0,
            };
            let dt = c.dtype("dtype").or(like.as_ref().map(|t| t.dtype())).unwrap_or(DType::F32);
            single(full(&shape, v, dt, device)?)
        }
        "full_like" | "zeros_like" | "ones_like" | "empty_like" => {
            let x = c.t(0, "self")?;
            let v = match name {
                "full_like" => c.f(1, "fill_value", None)?,
                "ones_like" => 1.0,
                _ => 0.0,
            };
            single(full(x.dims(), v, c.dtype("dtype").unwrap_or(x.dtype()), x.device())?)
        }
        "scalar_tensor" => {
            let v = c.f(0, "s", None)?;
            single(full(&[], v, c.dtype("dtype").unwrap_or(DType::F32), device)?)
        }
        "arange" => {
            let (start, end, step) = match overload {
                "default" => (0.0, c.f(0, "end", None)?, 1.0),
                "start" => (c.f(0, "start", None)?, c.f(1, "end", None)?, 1.0),
                _ => (c.f(0, "start", None)?, c.f(1, "end", None)?, c.f(2, "step", Some(1.0))?),
            };
            let n = ((end - start) / step).ceil().max(0.0) as usize;
            let vals: Vec<f64> = (0..n).map(|i| start + i as f64 * step).collect();
            let dt = c.dtype("dtype").unwrap_or(if [start, end, step].iter().all(|v| v.fract() == 0.0) { DType::I64 } else { DType::F32 });
            single(moved(&Tensor::new(vals.as_slice(), &Device::Cpu)?.to_dtype(dt)?, device)?)
        }
        "copy" => {
            let (dst, src) = (c.t(0, "self")?, c.t(1, "src")?);
            single(src.to_dtype(dst.dtype())?.broadcast_as(dst.shape())?.contiguous()?)
        }
        "any" => {
            let x = c.t(0, "self")?;
            let x_f32 = x.to_dtype(DType::F32)?.abs()?;
            let dims = c.is(1, "dim")?;
            let keepdim = c.b(2, "keepdim", false)?;
            let reduced = if dims.is_empty() {
                if keepdim {
                    let all_dims: Vec<usize> = (0..x.rank()).collect();
                    x_f32.sum_keepdim(all_dims.as_slice())?
                } else {
                    x_f32.sum_all()?
                }
            } else {
                let norm: Vec<usize> = dims.iter().map(|&d| norm_dim(d, x.rank())).collect::<Result<_>>()?;
                if keepdim { x_f32.sum_keepdim(norm.as_slice())? } else { x_f32.sum(norm.as_slice())? }
            };
            let zero = full(reduced.dims(), 0.0, DType::F32, x.device())?;
            single(reduced.gt(&zero)?)
        }
        "sym_size" => {
            let x = c.t(0, "self")?;
            let d = norm_dim(c.i(1, "dim", None)?, x.rank())?;
            let sz = x.dim(d)? as i64;
            single(Tensor::new(sz, device)?)
        }
        "_local_scalar_dense" => {
            let x = c.t(0, "self")?;
            single(x)
        }
        "_fused_rope_neox" => {
            // Fused NeoX half-split rotary embedding:
            //   out = x * cos + cat([-x[..., D/2:], x[..., :D/2]], -1) * sin
            // Uses Candle's fused rotary_emb::rope kernel (single CUDA kernel on GPU)
            // when `x` is 4D [B, H, T, D] and `cos`/`sin` have matching [B, 1, T, D] layout.
            let x = c.t(0, "x")?;
            let cos = c.t(1, "cos")?;
            let sin = c.t(2, "sin")?;
            let fallback = |x: &Tensor, cos: &Tensor, sin: &Tensor| -> Result<Tensor> {
                let d = x.dim(D::Minus1)?;
                let half = d / 2;
                let x1 = x.narrow(D::Minus1, 0, half)?;
                let x2 = x.narrow(D::Minus1, half, d - half)?;
                let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
                let dt = promote(promote(x.dtype(), cos.dtype()), sin.dtype());
                let xd = x.to_dtype(dt)?;
                let rd = rot.to_dtype(dt)?;
                let cd = cos.to_dtype(dt)?;
                let sd = sin.to_dtype(dt)?;
                Ok(xd.broadcast_mul(&cd)?.broadcast_add(&rd.broadcast_mul(&sd)?)?)
            };
            if x.rank() == 4 {
                let (b, _h, t, d) = x.dims4()?;
                let half = d / 2;
                if d % 2 == 0 && one_row_per_token(&cos, b, t, d) && one_row_per_token(&sin, b, t, d) {
                    let c_half = cos.narrow(D::Minus1, 0, half)?.reshape((b, t, half))?;
                    let s_half = sin.narrow(D::Minus1, 0, half)?.reshape((b, t, half))?;
                    let c_half = if b == 1 { c_half.squeeze(0)? } else { c_half };
                    let s_half = if b == 1 { s_half.squeeze(0)? } else { s_half };
                    let c_half = c_half.to_dtype(x.dtype())?.contiguous()?;
                    let s_half = s_half.to_dtype(x.dtype())?.contiguous()?;
                    single(candle_nn::rotary_emb::rope(&x.contiguous()?, &c_half, &s_half)?)
                } else {
                    single(fallback(&x, &cos, &sin)?)
                }
            } else {
                single(fallback(&x, &cos, &sin)?)
            }
        }
        "_rope_angles" => {
            // What `_fused_rope_neox_thd` makes of its cos and sin, once for
            // all layers; the two as they are when it has to broadcast them.
            let (x, cos, sin) = (c.t(0, "x")?, c.t(1, "cos")?, c.t(2, "sin")?);
            if rope_angles_fit(&x, &cos, &sin)? {
                vec![rope_angle(&x, &cos)?, rope_angle(&x, &sin)?]
            } else {
                vec![cos, sin]
            }
        }
        "_fused_rope_neox_thd" => {
            // Same rotation as `_fused_rope_neox`, but `x` stays in its
            // `[B, T, H, D]` layout (no permute round-trip): candle's fused
            // `rope_thd`. cos/sin keep the `[B, 1, T, D]` layout.
            let x = c.t(0, "x")?;
            let cos = c.t(1, "cos")?;
            let sin = c.t(2, "sin")?;
            let (b, t, _h, d) = x.dims4()?;
            let half = d / 2;
            // Halves come from `_rope_angles`.
            let ready = d % 2 == 0 && [&cos, &sin].iter().all(|a| a.dims() == [b, t, half] || (b == 1 && a.dims() == [t, half]));
            if ready || rope_angles_fit(&x, &cos, &sin)? {
                let (cos, sin) = if ready { (cos, sin) } else { (rope_angle(&x, &cos)?, rope_angle(&x, &sin)?) };
                single(candle_nn::rotary_emb::rope_thd(&x.contiguous()?, &cos.to_dtype(x.dtype())?, &sin.to_dtype(x.dtype())?)?)
            } else {
                // Exact formula with cos/sin moved to [B, T, 1, D].
                let ct = cos.transpose(1, 2)?;
                let st = sin.transpose(1, 2)?;
                let x1 = x.narrow(D::Minus1, 0, half)?;
                let x2 = x.narrow(D::Minus1, half, d - half)?;
                let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
                let dt = promote(promote(x.dtype(), ct.dtype()), st.dtype());
                single(
                    x.to_dtype(dt)?
                        .broadcast_mul(&ct.to_dtype(dt)?)?
                        .broadcast_add(&rot.to_dtype(dt)?.broadcast_mul(&st.to_dtype(dt)?)?)?,
                )
            }
        }
        _ => bail!("aten op `{target}` is not implemented in llm-rs's ATen executor"),
    };

    if res.len() != outputs.len() {
        bail!("{target}: produced {} outputs, graph expects {}", res.len(), outputs.len());
    }
    for (name, t) in outputs.iter().zip(res) {
        tensors.insert(name.clone(), put(t)?);
    }
    Ok(())
}

/// Whether a rotary table holds `[b, 1, t, d]` (leading ones may be missing).
/// The number of elements does not tell: `[1, t, 1, d]` has as many, and
/// against `[b, h, t, d]` that is a row per head when `t == h`.
fn one_row_per_token(table: &Tensor, b: usize, t: usize, d: usize) -> bool {
    let want = [b, 1, t, d];
    let dims = table.dims();
    dims.len() >= 2 && dims.len() <= 4 && want.ends_with(dims) && want[..4 - dims.len()].iter().all(|&n| n == 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(target: &str, args: Vec<AtenArg>, inputs: &[(&str, Tensor)], n_out: usize) -> Result<Vec<Tensor>> {
        let mut map: HashMap<String, Tensor> = inputs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        let outs: Vec<String> = (0..n_out).map(|i| format!("o{i}")).collect();
        execute(target, &args, &BTreeMap::new(), &outs, &mut map, &Device::Cpu, 1, |w| Err(anyhow!("no weight {w}")))?;
        Ok(outs.iter().map(|o| map[o].clone()).collect())
    }

    #[test]
    fn constants_need_no_f64_and_may_be_empty() -> Result<()> {
        let dev = Device::Cpu;
        assert_eq!(full(&[2, 2], 1.5, DType::BF16, &dev)?.to_dtype(DType::F32)?.to_vec2::<f32>()?, [[1.5; 2]; 2]);
        assert_eq!(full(&[], f64::NEG_INFINITY, DType::F32, &dev)?.to_scalar::<f32>()?, f32::NEG_INFINITY);
        assert_eq!(full(&[3], (1i64 << 40) as f64, DType::I64, &dev)?.to_vec1::<i64>()?, [1 << 40; 3]);
        assert_eq!(full(&[0, 4], 1.0, DType::F32, &dev)?.dims(), [0, 4]);
        assert_eq!(made(Vec::<u32>::new(), 0, &dev)?.dims(), [0]);
        Ok(())
    }

    #[test]
    fn promotion_and_broadcast() -> Result<()> {
        let a = Tensor::new(&[[1f32, 2.], [3., 4.]], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let b = Tensor::new(&[10f32, 20.], &Device::Cpu)?;
        let o = run("aten.add.Tensor", vec![AtenArg::Act("a".into()), AtenArg::Act("b".into())], &[("a", a), ("b", b)], 1)?;
        assert_eq!(o[0].dtype(), DType::F32);
        assert_eq!(o[0].to_vec2::<f32>()?, vec![vec![11., 22.], vec![13., 24.]]);
        Ok(())
    }

    #[test]
    fn slice_with_open_end_and_negative_dim() -> Result<()> {
        let x = Tensor::arange(0f32, 10., &Device::Cpu)?.reshape((2, 5))?;
        let o = run(
            "aten.slice.Tensor",
            vec![AtenArg::Act("x".into()), AtenArg::Int(-1), AtenArg::Int(1), AtenArg::Int(i64::MAX), AtenArg::Int(2)],
            &[("x", x)],
            1,
        )?;
        assert_eq!(o[0].to_vec2::<f32>()?, vec![vec![1., 3.], vec![6., 8.]]);
        Ok(())
    }

    #[test]
    fn softplus_and_its_relatives_keep_small_numbers() -> Result<()> {
        let device = gpu()?;
        let v = [-30f32, -12., -6., -4.7, -1., -1e-3, 0., 1e-4, 9e-3, 0.5, 3., 40.];
        let x = Tensor::new(&v, &device)?;
        for (op, f) in [
            ("aten.softplus.default", (|x| x.exp().ln_1p()) as fn(f64) -> f64),
            ("aten.log1p.default", |x| x.ln_1p()),
            ("aten.expm1.default", |x| x.exp_m1()),
        ] {
            for half in [false, true] {
                let t = if half { x.to_dtype(DType::BF16)? } else { x.clone() };
                let seen = t.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                let y = run(op, vec![AtenArg::Act("x".into())], &[("x", t)], 1)?;
                let y = y[0].to_dtype(DType::F32)?.to_vec1::<f32>()?;
                for (x, y) in seen.iter().zip(y) {
                    let want = f(f64::from(*x));
                    // `ln(1 + x)` has no value from -1 down.
                    if want.is_finite() {
                        let limit = if half { 4e-3 } else { 2e-5 };
                        assert!((f64::from(y) - want).abs() <= limit * want.abs(), "{op} of {x}: {y}, not {want}");
                    }
                }
            }
        }
        Ok(())
    }

    /// The GPU when there is one.
    fn gpu() -> Result<Device> {
        Ok(if cfg!(feature = "metal") { Device::metal_if_available(0)? } else { Device::cuda_if_available(0)? })
    }

    /// On the GPU when there is one: its own sort mixes equal values, and
    /// takes short rows only.
    #[test]
    fn sort_keeps_the_order_of_equal_values() -> Result<()> {
        let device = gpu()?;
        for n in [7usize, 300, 8192, 9000] {
            let rows: Vec<f32> = (0..2 * n)
                .map(|i| match i * 7919 % 11 {
                    0..5 => 0.0,
                    5 => f32::NEG_INFINITY,
                    6 => 1e-45,
                    7 => 1.0,
                    8 => 1.0 + f32::EPSILON,
                    9 => -3e38,
                    _ => f32::INFINITY,
                })
                .collect();
            let x = Tensor::from_vec(rows.clone(), (2, n), &device)?;
            for descending in [false, true] {
                let (values, at) = sort_rows(&x, descending)?;
                let (values, at) = (values.to_vec2::<f32>()?, at.to_vec2::<u32>()?);
                for (r, row) in rows.chunks(n).enumerate() {
                    let mut want: Vec<u32> = (0..n as u32).collect();
                    want.sort_by(|&a, &b| {
                        let o = row[a as usize].total_cmp(&row[b as usize]);
                        if descending { o.reverse() } else { o }
                    });
                    assert!(at[r] == want, "row {r} of {n}, descending: {descending}");
                    assert!(values[r].iter().zip(&want).all(|(v, &i)| *v == row[i as usize]));
                }
            }
        }
        Ok(())
    }

    /// Runs on the GPU when there is one: only there did an empty selection fail.
    #[test]
    fn a_selection_of_nothing_is_empty() -> Result<()> {
        let device = gpu()?;
        let x = Tensor::arange(0f32, 10., &device)?.reshape((2, 5))?;
        let step = |start, end| {
            vec![AtenArg::Act("x".into()), AtenArg::Int(-1), AtenArg::Int(start), AtenArg::Int(end), AtenArg::Int(3)]
        };
        let o = run("aten.slice.Tensor", step(2, 0), &[("x", x.clone())], 1)?;
        assert_eq!(o[0].dims(), &[2, 0]);
        let none = Tensor::zeros((2, 0), DType::F32, &device)?;
        let mut args = step(2, 0);
        args.insert(1, AtenArg::Act("s".into()));
        let o = run("aten.slice_scatter.default", args, &[("x", x.clone()), ("s", none)], 1)?;
        assert_eq!(o[0].to_vec2::<f32>()?, x.to_vec2::<f32>()?);
        let at = Tensor::zeros(0, DType::I64, &device)?;
        let args = vec![AtenArg::Act("x".into()), AtenArg::Int(0), AtenArg::Act("i".into())];
        let o = run("aten.index_select.default", args, &[("x", x), ("i", at)], 1)?;
        assert_eq!(o[0].dims(), &[0, 5]);
        let (a, b) = (AtenArg::Act("a".into()), AtenArg::Act("b".into()));
        let none = Tensor::zeros((2, 0), DType::F32, &device)?;
        let inputs = [("a", none.clone()), ("b", Tensor::ones((2, 1), DType::F32, &device)?)];
        let o = run("aten.add.Tensor", vec![a.clone(), b.clone()], &inputs, 1)?;
        assert_eq!(o[0].dims(), &[2, 0]);
        assert!(o[0].device().same_device(&device));
        let o = run("aten.cat.default", vec![AtenArg::Acts(vec![a.clone(), b]), AtenArg::Int(1)], &inputs, 1)?;
        assert_eq!(o[0].dims(), &[2, 1]);
        // A sum over nothing is zero, not empty.
        let o = run("aten.sum.dim_IntList", vec![a, AtenArg::Ints(vec![1])], &inputs, 1)?;
        assert_eq!(o[0].to_vec1::<f32>()?, vec![0., 0.]);
        assert!(o[0].device().same_device(&device));
        Ok(())
    }

    #[test]
    fn layer_norm_returns_three_outputs() -> Result<()> {
        let x = Tensor::new(&[[1f32, 3.]], &Device::Cpu)?;
        let o = run(
            "aten.native_layer_norm.default",
            vec![AtenArg::Act("x".into()), AtenArg::Ints(vec![2]), AtenArg::None, AtenArg::None, AtenArg::Float(0.0)],
            &[("x", x)],
            3,
        )?;
        assert_eq!(o.len(), 3);
        let y = o[0].to_vec2::<f32>()?;
        assert!((y[0][0] + 1.0).abs() < 1e-4 && (y[0][1] - 1.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn fused_rope_neox_matches_rotate_half() -> Result<()> {
        // [B=1, H=2, T=3, D=4]
        let x = Tensor::arange(1f32, 25., &Device::Cpu)?.reshape((1, 2, 3, 4))?;
        let freqs = Tensor::new(&[0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6], &Device::Cpu)?.reshape((1, 1, 3, 2))?;
        let cos = Tensor::cat(&[&freqs.cos()?, &freqs.cos()?], D::Minus1)?;
        let sin = Tensor::cat(&[&freqs.sin()?, &freqs.sin()?], D::Minus1)?;
        let out = run(
            "aten._fused_rope_neox.default",
            vec![AtenArg::Act("x".into()), AtenArg::Act("cos".into()), AtenArg::Act("sin".into())],
            &[("x", x.clone()), ("cos", cos.clone()), ("sin", sin.clone())],
            1,
        )?;
        let x1 = x.narrow(D::Minus1, 0, 2)?;
        let x2 = x.narrow(D::Minus1, 2, 2)?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        let expected = (x.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?)?;
        let max_diff = (out[0].clone() - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_diff < 1e-5, "max_diff={max_diff}");
        Ok(())
    }

    /// `x` as `[B, T, H, D]` with as many tokens as heads: the table's rows
    /// belong to dimension 1, though its size fits dimension 2 as well.
    #[test]
    fn fused_rope_neox_does_not_take_heads_for_tokens() -> Result<()> {
        let x = Tensor::arange(1f32, 17., &Device::Cpu)?.reshape((1, 2, 2, 4))?;
        let freqs = Tensor::new(&[0.1f32, 0.2, 0.3, 0.4], &Device::Cpu)?.reshape((1, 2, 1, 2))?;
        let (cos, sin) = (Tensor::cat(&[&freqs.cos()?; 2], 3)?, Tensor::cat(&[&freqs.sin()?; 2], 3)?);
        let args = || ["x", "cos", "sin"].map(|n| AtenArg::Act(n.into())).to_vec();
        let both = run("aten._fused_rope_neox.default", args(), &[("x", x.clone()), ("cos", cos.clone()), ("sin", sin.clone())], 1)?;
        for t in 0..2 {
            let one = |v: &Tensor| v.narrow(1, t, 1);
            let alone = run("aten._fused_rope_neox.default", args(), &[("x", one(&x)?), ("cos", one(&cos)?), ("sin", one(&sin)?)], 1)?;
            let d = (one(&both[0])? - &alone[0])?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(d < 1e-6, "token {t}: {d}");
        }
        Ok(())
    }

    /// Against `x[r] @ weight[experts[r]]`, row by row.
    #[test]
    fn expert_linear_keeps_the_order_of_rows() -> Result<()> {
        let x = Tensor::arange(0f32, 10., &Device::Cpu)?.reshape((5, 2))?;
        let w = Tensor::arange(0f32, 18., &Device::Cpu)?.reshape((3, 3, 2))?;
        let ids = [2i64, 0, 2, 1, 0];
        for transposed in [false, true] {
            let weight = if transposed { w.transpose(1, 2)?.contiguous()? } else { w.clone() };
            let args = vec![AtenArg::Act("x".into()), AtenArg::Act("w".into()), AtenArg::Act("e".into()), AtenArg::Bool(transposed)];
            let o = run("llm.expert_linear.default", args, &[("x", x.clone()), ("w", weight), ("e", Tensor::new(&ids, &Device::Cpu)?)], 1)?;
            for (r, &e) in ids.iter().enumerate() {
                let want = x.narrow(0, r, 1)?.matmul(&w.get(e as usize)?.t()?)?.to_vec2::<f32>()?;
                assert_eq!(o[0].narrow(0, r, 1)?.to_vec2::<f32>()?, want);
            }
        }
        let args = vec![AtenArg::Act("x".into()), AtenArg::Act("w".into()), AtenArg::Act("e".into())];
        assert!(run("llm.expert_linear.default", args, &[("x", x), ("w", w), ("e", Tensor::new(&[3i64; 5], &Device::Cpu)?)], 1).is_err());
        Ok(())
    }

    /// Values as torch gives them.
    #[test]
    fn selection_and_scatter_ops() -> Result<()> {
        let act = |n: &str| AtenArg::Act(n.into());
        let x = Tensor::new(&[[3f32, 1., 2.], [4., 6., 5.]], &Device::Cpu)?;
        let one = |target, args, extra: &[(&str, Tensor)], n| {
            let mut inputs = vec![("x", x.clone())];
            inputs.extend(extra.iter().cloned());
            run(target, args, &inputs, n)
        };
        let o = one("aten.topk.default", vec![act("x"), AtenArg::Int(2)], &[], 2)?;
        assert_eq!(o[0].to_vec2::<f32>()?, [[3., 2.], [6., 5.]]);
        assert_eq!(o[1].to_vec2::<i64>()?, [[0, 2], [1, 2]]);
        let o = one("aten.sort.default", vec![act("x"), AtenArg::Int(0), AtenArg::Bool(true)], &[], 2)?;
        assert_eq!(o[0].to_vec2::<f32>()?, [[4., 6., 5.], [3., 1., 2.]]);
        let o = one("aten.repeat.default", vec![act("x"), AtenArg::Ints(vec![2, 1])], &[], 1)?;
        assert_eq!(o[0].to_vec2::<f32>()?, [[3., 1., 2.], [4., 6., 5.], [3., 1., 2.], [4., 6., 5.]]);

        let at = ("i", Tensor::new(&[[2i64, 0], [1, 1]], &Device::Cpu)?);
        let src = ("s", Tensor::new(&[[10f32, 20.], [30., 40.]], &Device::Cpu)?);
        let o = one("aten.scatter_add.default", vec![act("x"), AtenArg::Int(1), act("i"), act("s")], &[at.clone(), src], 1)?;
        assert_eq!(o[0].to_vec2::<f32>()?, [[23., 1., 12.], [4., 76., 5.]]);
        let o = one("aten.scatter.value", vec![act("x"), AtenArg::Int(-1), act("i"), AtenArg::Float(0.)], &[at], 1)?;
        assert_eq!(o[0].to_vec2::<f32>()?, [[0., 1., 0.], [4., 0., 5.]]);

        // x[[1, -2], [0, 2]] = v
        let (r, c) = (Tensor::new(&[1i64, -2], &Device::Cpu)?, Tensor::new(&[0i64, 2], &Device::Cpu)?);
        let v = Tensor::new(&[7f32, 8.], &Device::Cpu)?;
        let args = vec![act("x"), AtenArg::OptActs(vec![Some(act("r")), Some(act("c"))]), act("v")];
        let o = one("aten.index_put.default", args.clone(), &[("r", r), ("c", c.clone()), ("v", v.clone())], 1)?;
        assert_eq!(o[0].to_vec2::<f32>()?, [[3., 1., 8.], [7., 6., 5.]]);
        let far = Tensor::new(&[1i64, 2], &Device::Cpu)?;
        assert!(one("aten.index_put.default", args, &[("r", far), ("c", c), ("v", v)], 1).is_err());
        Ok(())
    }

    /// `2 e^(iπ/2) * (3 + 4i) = -8 + 6i`
    #[test]
    fn complex_numbers_are_pairs() -> Result<()> {
        let act = |n: &str| AtenArg::Act(n.into());
        let (r, angle) = (Tensor::new(&[2f32], &Device::Cpu)?, Tensor::new(&[std::f32::consts::FRAC_PI_2], &Device::Cpu)?);
        let z = run("llm.polar.default", vec![act("r"), act("a")], &[("r", r), ("a", angle)], 1)?.remove(0);
        let w = Tensor::new(&[[[3f32, 4.]], [[0., 0.]]], &Device::Cpu)?;
        let y = run("llm.complex_mul.default", vec![act("w"), act("z")], &[("w", w), ("z", z)], 1)?.remove(0);
        assert_eq!(y.dims(), [2, 1, 2]);
        let y = y.flatten_all()?.to_vec1::<f32>()?;
        assert!((y[0] + 8.0).abs() < 1e-5 && (y[1] - 6.0).abs() < 1e-5, "{y:?}");
        Ok(())
    }

    /// A view of one number as 2^32 + 2^16 rows: their places need 33 bits.
    #[test]
    fn too_many_rows_to_index_is_an_error() -> Result<()> {
        let x = Tensor::zeros((1, 1), DType::U8, &Device::Cpu)?.broadcast_as((65536, 65537))?;
        let at = Tensor::new(&[65535i64], &Device::Cpu)?;
        let e = linear_index(&x, &[(0, at.clone()), (1, at)]).unwrap_err();
        assert!(e.to_string().contains("rows to index"), "{e}");
        Ok(())
    }

    /// `run` has a sequence of one token.
    #[test]
    fn sizes_follow_the_sequence() -> Result<()> {
        let x = Tensor::arange(0f32, 6., &Device::Cpu)?;
        let args = vec![AtenArg::Act("x".into()), AtenArg::SymInts(vec![[2, 1], [0, -1]])];
        assert_eq!(run("aten.view.default", args, &[("x", x)], 1)?[0].dims(), [3, 2]);
        let o = run("aten.arange.start_step", vec![AtenArg::Int(0), AtenArg::SymInt([3, 1])], &[], 1)?;
        assert_eq!(o[0].dims(), [4]);
        Ok(())
    }

    #[test]
    fn unknown_op_is_an_error() {
        let err = run("aten.frobnicate.default", vec![], &[], 1).unwrap_err();
        assert!(err.to_string().contains("not implemented"));
    }
}
