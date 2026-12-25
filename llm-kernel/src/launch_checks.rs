//! Host-side argument checks shared by the fused CUDA and Metal launchers.
//!
//! The kernels index every buffer from shapes derived on the host, so a
//! mismatched argument must be rejected here, before any `unsafe` launch.
//! Without these checks it would become an out-of-bounds device access.
//!
//! Device-resident slot tensors are length-checked only: checking their
//! values would need a device sync. The pool allocator keeps them in range.

use anyhow::{bail, Result};
use candle_core::Tensor;

/// `t` has exactly the shape `want`.
pub(crate) fn dims(op: &str, name: &str, t: &Tensor, want: &[usize]) -> Result<()> {
    if t.dims() != want {
        bail!("{op}: {name} has shape {:?}, expected {want:?}", t.dims());
    }
    Ok(())
}

/// A host slot index addresses a row of the state pool.
pub(crate) fn host_slot(op: &str, slot: u32, pool: &Tensor) -> Result<()> {
    let cap = pool.dim(0)?;
    if slot as usize >= cap {
        bail!("{op}: state slot {slot} out of range for a pool of {cap} slots");
    }
    Ok(())
}

/// One slot per sequence.
pub(crate) fn slot_list(op: &str, slots: &Tensor, seqs: usize) -> Result<()> {
    if slots.elem_count() != seqs {
        bail!("{op}: {} slots for {seqs} sequences", slots.elem_count());
    }
    Ok(())
}

/// Gated delta rule: `q`,`k`,`v` `[R, H, D]`, `decay`,`beta` `[R, H]`, where
/// R is sequences (decode) or tokens (prefill).
pub(crate) fn gated_delta(op: &str, q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Result<()> {
    let (r, h, d) = q.dims3()?;
    dims(op, "k", k, &[r, h, d])?;
    dims(op, "v", v, &[r, h, d])?;
    dims(op, "decay", decay, &[r, h])?;
    dims(op, "beta", beta, &[r, h])
}

/// Mamba-2: `x` `[R, H, P]`, `B`,`C` `[R, H, N]`, `dt`,`dA` `[R, H]`, `D` `[H]`.
pub(crate) fn mamba2(op: &str, x: &Tensor, b: &Tensor, c: &Tensor, dt: &Tensor, da: &Tensor, d_skip: &Tensor) -> Result<()> {
    let (r, h, _) = x.dims3()?;
    let n = b.dim(2)?;
    dims(op, "B", b, &[r, h, n])?;
    dims(op, "C", c, &[r, h, n])?;
    dims(op, "dt", dt, &[r, h])?;
    dims(op, "dA", da, &[r, h])?;
    if d_skip.elem_count() != h {
        bail!("{op}: D has {} values, expected {h}", d_skip.elem_count());
    }
    Ok(())
}
