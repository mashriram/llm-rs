//! Quantized CPU weights that are a view of memory owned elsewhere: a mapped
//! model file, or a larger tensor. Pages of a mapped file belong to the
//! system's file cache, so such weights cost no private memory and the system
//! can take the pages back when it runs short.

use std::borrow::Cow;
use std::sync::Arc;

use anyhow::{ensure, Result};
use candle_core::quantized::{GgmlDType, QStorage, QTensor, QuantizedType};
use candle_core::{CpuStorage, DType, Device, Tensor};
use half::f16;

/// Owner of bytes that stay at one address, unchanged, while it lives.
pub trait Bytes: Send + Sync {
    fn bytes(&self) -> &[u8];
}

impl Bytes for QTensor {
    fn bytes(&self) -> &[u8] {
        match self.data() {
            Ok(Cow::Borrowed(b)) => b,
            // Device tensors have no host bytes to lend.
            _ => &[],
        }
    }
}

struct View {
    owner: Arc<dyn Bytes>,
    start: usize,
    len: usize,
    dt: GgmlDType,
}

impl View {
    fn bytes(&self) -> &[u8] {
        // `tensor` checked the range, and an owner's bytes do not change.
        self.owner.bytes().get(self.start..self.start + self.len).unwrap_or(&[])
    }
}

/// A tensor of `dims` over `owner`'s bytes from `start`, on the CPU. Copies
/// them only when their address does not suit the format.
pub fn tensor(owner: &Arc<dyn Bytes>, start: usize, dt: GgmlDType, dims: &[usize]) -> Result<QTensor> {
    let elems: usize = dims.iter().product();
    ensure!(elems % dt.block_size() == 0, "{elems} elements are not whole blocks of {dt:?}");
    let len = elems / dt.block_size() * dt.type_size();
    let bytes = start.checked_add(len).and_then(|end| owner.bytes().get(start..end));
    let Some(bytes) = bytes else {
        anyhow::bail!("weight view: {len} bytes at {start} lie outside the {} there are", owner.bytes().len());
    };
    // Blocks hold 16- and 32-bit fields; plain floats are read as such.
    let storage = if bytes.as_ptr() as usize % 8 == 0 {
        QStorage::Cpu(Box::new(View { owner: owner.clone(), start, len, dt }))
    } else {
        QStorage::from_data(Cow::Owned(bytes.to_vec()), &Device::Cpu, dt)?
    };
    Ok(QTensor::new(storage, dims)?)
}

fn wrap(e: anyhow::Error) -> candle_core::Error {
    candle_core::Error::Msg(format!("{e:#}"))
}

impl QuantizedType for View {
    fn dtype(&self) -> GgmlDType {
        self.dt
    }

    fn matmul_t(&self, (m, k, n): (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> candle_core::Result<()> {
        if crate::cpu_qmat::supports(self.dt) {
            return crate::cpu_qmat::matmul_into(self.dt, self.bytes(), n, k, lhs, m, dst).map_err(wrap);
        }
        // Formats without a kernel here (plain floats, Q8K, Q8_1).
        self.dt.from_data(Cow::Borrowed(self.bytes())).matmul_t((m, k, n), lhs, dst)
    }

    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> candle_core::Result<()> {
        let lhs: Vec<f32> = lhs.iter().map(|v| v.to_f32()).collect();
        let mut out = vec![0f32; dst.len()];
        self.matmul_t(mkn, &lhs, &mut out)?;
        dst.iter_mut().zip(out).for_each(|(d, v)| *d = f16::from_f32(v));
        Ok(())
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> candle_core::Result<CpuStorage> {
        if hidden % self.dt.block_size() != 0 {
            candle_core::bail!("embedding width {hidden} is not whole blocks of {:?}", self.dt);
        }
        let row = hidden / self.dt.block_size() * self.dt.type_size();
        let mut picked = Vec::with_capacity(ids.len() * row);
        for &id in ids {
            let at = id as usize * row;
            match self.bytes().get(at..at + row) {
                Some(b) if (id as usize) < rows => picked.extend_from_slice(b),
                _ => candle_core::bail!("embedding id {id} is out of range for {rows} rows"),
            }
        }
        self.dt.from_data(Cow::Owned(picked)).dequantize(ids.len() * hidden)
    }

    fn dequantize(&self, elem_count: usize) -> candle_core::Result<CpuStorage> {
        self.dt.from_data(Cow::Borrowed(self.bytes())).dequantize(elem_count)
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.len
    }

    fn as_ptr(&self) -> *const u8 {
        self.bytes().as_ptr()
    }

    fn block_size(&self) -> usize {
        self.dt.block_size()
    }

    // candle writes only into storage it has just allocated itself. A view is
    // read-only and this interface cannot report an error.
    fn from_float(&mut self, _: &[f32]) {
        panic!("weight views are read-only");
    }

    fn from_float_imatrix(&mut self, _: &[f32], _: &[f32], _: usize) {
        panic!("weight views are read-only");
    }

    fn size(&self) -> usize {
        self.len
    }
}

/// Gives memory the allocator keeps after large frees back to the system.
/// Loading and probing free gigabytes in pieces glibc would otherwise hold.
pub fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's `malloc_trim` takes any padding, may be called from
        // any thread and only returns unused pages.
        unsafe { malloc_trim(0) };
    }
}

/// Zeros for something that outlives the step, such as cached keys. On Metal
/// candle hands out any free buffer that is large enough: a few KB would hold
/// tens of MB that a prompt has just worked in, and the next layer would need as
/// much again. Uploaded data always gets a buffer of its own size.
pub fn kept_zeros(shape: impl Into<candle_core::Shape>, dtype: DType, device: &Device) -> Result<Tensor> {
    let shape = shape.into();
    if !device.is_metal() {
        return Ok(Tensor::zeros(shape, dtype, device)?);
    }
    let n = shape.elem_count();
    Ok(match dtype {
        DType::U8 => Tensor::from_vec(vec![0u8; n], shape, device)?,
        DType::BF16 => Tensor::from_vec(vec![half::bf16::ZERO; n], shape, device)?,
        DType::F16 => Tensor::from_vec(vec![half::f16::ZERO; n], shape, device)?,
        DType::F32 => Tensor::from_vec(vec![0f32; n], shape, device)?,
        other => anyhow::bail!("nothing is kept in {other:?} on Metal"),
    })
}

/// Returns the memory of dropped tensors to the device. CUDA frees into a
/// pool that lets go of a block only when nothing in it is in use: call this
/// right after dropping something large, before the next allocation moves in.
pub fn release_device_memory(device: &Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = device {
        use candle_core::cuda_backend::cudarc::driver::sys;
        device.synchronize()?;
        let stream = d.cuda_stream();
        let context = stream.context();
        context.bind_to_thread()?;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        // SAFETY: the context is current and its device valid; `pool` is
        // written before it is read, and trimming only releases memory that
        // no allocation uses.
        unsafe {
            let found = sys::cuDeviceGetDefaultMemPool(&mut pool, context.cu_device());
            // Without pools (some Tegra and virtual GPUs) memory is freed at once.
            if found == sys::cudaError_enum::CUDA_ERROR_NOT_SUPPORTED {
                return Ok(());
            }
            found.result()?;
            sys::cuMemPoolTrimTo(pool, 0).result()?;
        }
    }
    let _ = device;
    Ok(())
}

/// Device memory held through the allocator, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceMemory {
    /// Bytes of live tensors.
    pub used: u64,
    /// Bytes taken from the device, live or kept for reuse.
    pub reserved: u64,
    /// Most bytes live at once since the last call.
    pub peak: u64,
}

/// What this process holds on `device`, and restarts the peak. `None` when
/// the device's allocator does not report it.
pub fn device_memory(device: &Device) -> Result<Option<DeviceMemory>> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = device {
        use candle_core::cuda_backend::cudarc::driver::sys::{self, CUmemPool_attribute_enum as Attr};
        let stream = d.cuda_stream();
        let context = stream.context();
        context.bind_to_thread()?;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        // SAFETY: the context is current and its device valid; `pool` is
        // written before it is read, and each of these attributes is a u64.
        unsafe {
            let found = sys::cuDeviceGetDefaultMemPool(&mut pool, context.cu_device());
            // Some Tegra and virtual GPUs have no pools.
            if found == sys::cudaError_enum::CUDA_ERROR_NOT_SUPPORTED {
                return Ok(None);
            }
            found.result()?;
            let read = |attr| -> Result<u64> {
                let mut v = 0u64;
                sys::cuMemPoolGetAttribute(pool, attr, (&mut v as *mut u64).cast()).result()?;
                Ok(v)
            };
            let m = DeviceMemory {
                used: read(Attr::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
                reserved: read(Attr::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
                peak: read(Attr::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
            };
            let mut zero = 0u64;
            sys::cuMemPoolSetAttribute(pool, Attr::CU_MEMPOOL_ATTR_USED_MEM_HIGH, (&mut zero as *mut u64).cast()).result()?;
            return Ok(Some(m));
        }
    }
    let _ = device;
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QMatMul;
    use candle_core::{Module, Tensor};

    /// Not in the large buffer that has just become free, which it would keep.
    #[cfg(feature = "metal")]
    #[test]
    fn what_is_kept_has_a_buffer_of_its_own_size() -> Result<()> {
        let device = Device::new_metal(0)?;
        drop(Tensor::zeros(32 << 20, DType::U8, &device)?);
        for dtype in [DType::U8, DType::F16, DType::BF16, DType::F32] {
            let kept = kept_zeros((4, 256), dtype, &device)?;
            let (storage, _) = kept.storage_and_layout();
            let candle_core::Storage::Metal(m) = &*storage else { panic!("not on Metal") };
            assert_eq!(m.buffer().length(), 1024 * dtype.size_in_bytes(), "{dtype:?}");
            assert_eq!(kept.to_dtype(DType::F32)?.sqr()?.sum_all()?.to_scalar::<f32>()?, 0.0);
        }
        Ok(())
    }

    #[test]
    fn a_view_behaves_like_its_owner() -> Result<()> {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (3, 40, 256), &dev)?;
        let x = Tensor::randn(0f32, 1.0, (9, 256), &dev)?;
        for dt in [GgmlDType::Q4K, GgmlDType::Q5_1, GgmlDType::F16, GgmlDType::F32] {
            let whole = QTensor::quantize(&w, dt)?;
            let dense = whole.dequantize(&dev)?;
            let part = whole.data()?.len() / 3;
            let owner: Arc<dyn Bytes> = Arc::new(whole);
            for e in 0..3 {
                let v = tensor(&owner, e * part, dt, &[40, 256])?;
                let want = dense.get(e)?;
                assert_eq!(v.dequantize(&dev)?.to_vec2::<f32>()?, want.to_vec2::<f32>()?);
                assert_eq!(v.data()?.as_ptr(), owner.bytes()[e * part..].as_ptr(), "{dt:?} was copied");
                let y = QMatMul::from_qtensor(v)?.forward(&x)?;
                let want = x.matmul(&want.t()?)?;
                let diff = (y - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(diff < 0.02 * want.abs()?.max_all()?.to_scalar::<f32>()?, "{dt:?}: {diff}");
            }
            assert!(tensor(&owner, 2 * part + 8, dt, &[40, 256]).is_err());
            assert!(tensor(&owner, usize::MAX - 8, dt, &[40, 256]).is_err());
        }
        Ok(())
    }
}
