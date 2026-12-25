//! A GGUF file mapped into memory: the header parsed once, tensors copied
//! straight from the mapping to where they run, and lookup tables read in
//! place.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::{gguf_file, GgmlDType, QStorage, QTensor};
use candle_core::{Device, Tensor};
use llm_kernel::weight_view::{self, Bytes};
use memmap2::Mmap;
use parking_lot::{Condvar, Mutex};

use super::st_map::SafetensorsMap;

/// Blocks hold 16- and 32-bit fields; 8 covers every format.
const ALIGN: usize = 8;

pub struct GgufMap {
    mmap: Mmap,
    pub content: gguf_file::Content,
}

impl GgufMap {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let file = File::open(path).with_context(|| format!("Failed to open GGUF file: {path:?}"))?;
        // SAFETY: a mapping turns invalid if the file is truncated while it is
        // in use. Model files are not rewritten while an engine serves them;
        // replacing one by renaming a new file over it is safe.
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("Failed to map GGUF file: {path:?}"))?;
        // The parser reads length-prefixed strings one by one: from memory
        // that costs nothing, from a file it is two system calls each.
        let content = super::gguf::read_content(&mut std::io::Cursor::new(&mmap[..]))?;
        Ok(Arc::new(Self { mmap, content }))
    }

    /// `(dtype, shape, bytes)` of a tensor, checked against the file's size.
    fn raw(&self, name: &str) -> Result<(GgmlDType, &[usize], &[u8])> {
        let info = self.content.tensor_infos.get(name).ok_or_else(|| anyhow!("cannot find tensor info for {name}"))?;
        let (elems, block) = (info.shape.elem_count(), info.ggml_dtype.block_size());
        if elems % block != 0 {
            bail!("{name}: {elems} elements are not whole blocks of {block}");
        }
        let len = elems / block * info.ggml_dtype.type_size();
        let start = self.content.tensor_data_offset.saturating_add(info.offset) as usize;
        let bytes = start
            .checked_add(len)
            .and_then(|end| self.mmap.get(start..end))
            .ok_or_else(|| anyhow!("{name}: needs {len} bytes at offset {start}, the file has {}", self.mmap.len()))?;
        Ok((info.ggml_dtype, info.shape.dims(), bytes))
    }

    /// A tensor on `dev`: copied to an accelerator, on the host a view of the
    /// file.
    pub fn tensor(self: &Arc<Self>, name: &str, dev: &Device) -> Result<QTensor> {
        let (dt, dims, bytes) = self.raw(name)?;
        if dev.is_cpu() {
            let start = bytes.as_ptr() as usize - self.mmap.as_ptr() as usize;
            let owner: Arc<dyn Bytes> = self.clone();
            return weight_view::tensor(&owner, start, dt, dims).with_context(|| format!("Failed to load tensor {name}"));
        }
        qtensor(dt, dims, bytes, dev).with_context(|| format!("Failed to load tensor {name}"))
    }

    /// Lets go of pages already copied to an accelerator. They stay in the
    /// system's file cache, and reading them again brings them back.
    pub fn release_pages(&self) {
        #[cfg(unix)]
        // SAFETY: the mapping is read-only and backed by the file, so dropped
        // pages are read from it again on the next access.
        let _ = unsafe { self.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
    }

    /// Reads the pages of `names` from disk ahead of the copies that need
    /// them, on as many threads as there are workers.
    pub fn read_ahead(&self, names: &[String]) {
        const CHUNK: usize = 8 << 20;
        let chunks: Vec<&[u8]> = names.iter().filter_map(|n| self.raw(n).ok()).flat_map(|r| r.2.chunks(CHUNK)).collect();
        for_each_parallel(chunks.len(), |i| {
            let sum = chunks[i].iter().step_by(4096).fold(0u8, |a, &b| a ^ b);
            std::hint::black_box(sum);
        });
    }
}

impl Bytes for GgufMap {
    fn bytes(&self) -> &[u8] {
        &self.mmap
    }
}

fn qtensor(dt: GgmlDType, dims: &[usize], bytes: &[u8], dev: &Device) -> Result<QTensor> {
    // Files may declare a smaller alignment than the blocks need.
    let storage = if bytes.as_ptr() as usize % ALIGN == 0 {
        QStorage::from_data(Cow::Borrowed(bytes), dev, dt)?
    } else {
        QStorage::from_data(Cow::Owned(bytes.to_vec()), dev, dt)?
    };
    Ok(QTensor::new(storage, dims)?)
}

/// Threads that read and decode weights during a load.
pub fn load_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8))
}

/// `f(0..n)` on several threads, in no particular order.
pub fn for_each_parallel(n: usize, f: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    };
    std::thread::scope(|s| {
        for _ in 1..load_threads().min(n) {
            s.spawn(work);
        }
        work();
    });
}

/// `f(0..n)` on several threads, results in order.
pub fn map_parallel<T: Send>(n: usize, f: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let out: Vec<parking_lot::Mutex<Option<Result<T>>>> = (0..n).map(|_| parking_lot::Mutex::new(None)).collect();
    for_each_parallel(n, |i| *out[i].lock() = Some(f(i)));
    out.into_iter().map(|m| m.into_inner().unwrap_or_else(|| Err(anyhow!("a load worker stopped early")))).collect()
}

/// `f(0..n)` on several threads, each result handed to `sink` on this thread
/// in order. Workers run at most `ahead` results in front of `sink`, so memory
/// holds no more than that; an error from either side ends the work.
pub fn map_in_order<T: Send>(
    n: usize,
    ahead: usize,
    f: impl Fn(usize) -> Result<T> + Sync,
    mut sink: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    struct State<T> {
        next: usize,
        taken: usize,
        ready: HashMap<usize, Result<T>>,
        workers: usize,
        stop: bool,
    }
    /// Reports a worker's end, also when it panics.
    struct Leave<'a, T>(&'a Mutex<State<T>>, &'a Condvar);
    impl<T> Drop for Leave<'_, T> {
        fn drop(&mut self) {
            self.0.lock().workers -= 1;
            self.1.notify_all();
        }
    }
    let workers = load_threads().min(n);
    let state = Mutex::new(State { next: 0, taken: 0, ready: HashMap::new(), workers, stop: false });
    let changed = Condvar::new();
    let work = || {
        let _leave = Leave(&state, &changed);
        loop {
            let i = {
                let mut s = state.lock();
                while !s.stop && s.next < n && s.next >= s.taken + ahead.max(1) {
                    changed.wait(&mut s);
                }
                if s.stop || s.next >= n {
                    return;
                }
                s.next += 1;
                s.next - 1
            };
            let r = f(i);
            state.lock().ready.insert(i, r);
            changed.notify_all();
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(work);
        }
        let mut drain = || -> Result<()> {
            for i in 0..n {
                let r = {
                    let mut s = state.lock();
                    loop {
                        if let Some(r) = s.ready.remove(&i) {
                            s.taken = i + 1;
                            break r;
                        }
                        if s.workers == 0 {
                            break Err(anyhow!("a load worker stopped early"));
                        }
                        changed.wait(&mut s);
                    }
                };
                changed.notify_all();
                sink(i, r?)?;
            }
            Ok(())
        };
        let out = drain();
        state.lock().stop = true;
        changed.notify_all();
        out
    })
}

/// An embedding table left in the mapped file. A step expands only the rows
/// it looks up, so a table costs neither load time nor private memory.
#[derive(Clone)]
pub struct HostTable {
    map: Source,
    name: String,
    rows: usize,
    cols: usize,
}

#[derive(Clone)]
enum Source {
    Gguf(Arc<GgufMap>),
    Safetensors(Arc<SafetensorsMap>),
}

impl HostTable {
    /// `None` when the tensor is not a table whose rows are whole blocks.
    pub fn new(map: &Arc<GgufMap>, name: &str) -> Result<Option<Self>> {
        let (dt, dims, _) = map.raw(name)?;
        let &[rows, cols] = dims else { return Ok(None) };
        Ok((cols % dt.block_size() == 0).then(|| Self { map: Source::Gguf(map.clone()), name: name.to_string(), rows, cols }))
    }

    /// `None` when the tensor is not a table of floating-point rows.
    pub fn from_safetensors(map: &Arc<SafetensorsMap>, name: &str) -> Result<Option<Self>> {
        let Some((_, &[rows, cols], _)) = map.raw_float(name)? else { return Ok(None) };
        Ok(Some(Self { map: Source::Safetensors(map.clone()), name: name.to_string(), rows, cols }))
    }

    fn raw(&self) -> Result<(GgmlDType, &[usize], &[u8])> {
        match &self.map {
            Source::Gguf(m) => m.raw(&self.name),
            Source::Safetensors(m) => m.raw_float(&self.name)?.ok_or_else(|| anyhow!("{} is not a floating-point tensor", self.name)),
        }
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Rows `ids` as `[ids.len(), cols]` F32 on the host.
    pub fn rows(&self, ids: &[u32]) -> Result<Tensor> {
        let (dt, _, bytes) = self.raw()?;
        let len = self.cols / dt.block_size() * dt.type_size();
        let mut picked = Vec::with_capacity(ids.len() * len);
        for &id in ids {
            let at = id as usize * len;
            let row = bytes.get(at..at + len).ok_or_else(|| anyhow!("{}: row {id} of {}", self.name, self.rows))?;
            picked.extend_from_slice(row);
        }
        Ok(qtensor(dt, &[ids.len(), self.cols], &picked, &Device::Cpu)?.dequantize(&Device::Cpu)?)
    }

    /// The whole table, for users other than a lookup.
    pub fn to_qtensor(&self) -> Result<QTensor> {
        match &self.map {
            Source::Gguf(m) => m.tensor(&self.name, &Device::Cpu),
            Source::Safetensors(_) => {
                let (dt, dims, bytes) = self.raw()?;
                qtensor(dt, dims, bytes, &Device::Cpu)
            }
        }
    }

    /// The table quantized to `dt` on the host, or `None` when its rows are
    /// not whole blocks.
    pub fn quantize(&self, dt: GgmlDType) -> Result<Option<QTensor>> {
        if self.cols == 0 || self.cols % dt.block_size() != 0 {
            return Ok(None);
        }
        let (stored, _, bytes) = self.raw()?;
        let len = self.cols / stored.block_size() * stored.type_size();
        llm_kernel::linear::quantize_rows(self.rows, self.cols, dt, |start, n| {
            let part = bytes.get(start * len..(start + n) * len).ok_or_else(|| anyhow!("{}: rows {start}+{n} of {}", self.name, self.rows))?;
            Ok(qtensor(stored, &[n, self.cols], part, &Device::Cpu)?.dequantize(&Device::Cpu)?)
        })
        .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn mapped_tensors_and_table_rows_equal_the_stored_ones() -> Result<()> {
        let dev = Device::Cpu;
        let path = std::env::temp_dir().join(format!("llm_gguf_map_{}.gguf", std::process::id()));
        let table = Tensor::randn(0f32, 1.0, (50, 256), &dev)?;
        for dt in [GgmlDType::Q4K, GgmlDType::Q8_0, GgmlDType::F16] {
            let q = QTensor::quantize(&table, dt)?;
            let odd = QTensor::quantize(&Tensor::arange(0f32, 3.0, &dev)?, GgmlDType::F32)?;
            gguf_file::write(&mut File::create(&path)?, &[], &[("odd", &odd), ("table", &q)])?;
            let map = GgufMap::open(&path)?;
            map.read_ahead(&["odd".into(), "table".into()]);
            assert_eq!(map.tensor("odd", &dev)?.dequantize(&dev)?.to_vec1::<f32>()?, [0.0, 1.0, 2.0]);
            let want = q.dequantize(&dev)?.to_dtype(DType::F32)?;
            assert_eq!(map.tensor("table", &dev)?.dequantize(&dev)?.to_vec2::<f32>()?, want.to_vec2::<f32>()?);
            let t = HostTable::new(&map, "table")?.ok_or_else(|| anyhow!("not a table"))?;
            let ids = [49u32, 0, 7, 7];
            let picked = want.index_select(&Tensor::new(&ids, &dev)?, 0)?;
            assert_eq!(t.rows(&ids)?.to_vec2::<f32>()?, picked.to_vec2::<f32>()?);
            assert!(t.rows(&[50]).is_err());
            assert!(HostTable::new(&map, "odd")?.is_none());
        }
        std::fs::remove_file(&path)?;
        Ok(())
    }

    #[test]
    fn map_parallel_keeps_order_and_reports_errors() {
        assert_eq!(map_parallel(100, |i| Ok(i * 2)).unwrap(), (0..100).map(|i| i * 2).collect::<Vec<_>>());
        assert!(map_parallel(100, |i| if i == 63 { Err(anyhow!("no")) } else { Ok(i) }).is_err());
    }

    #[test]
    fn map_in_order_is_ordered_bounded_and_stops_on_errors() -> Result<()> {
        let (made, seen) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let mut got = Vec::new();
        map_in_order(
            200,
            5,
            |i| {
                assert!(i < seen.load(Ordering::SeqCst) + 1 + 5);
                made.fetch_add(1, Ordering::SeqCst);
                Ok(i * 2)
            },
            |i, v| {
                seen.store(i + 1, Ordering::SeqCst);
                got.push(v);
                Ok(())
            },
        )?;
        assert_eq!(got, (0..200).map(|i| i * 2).collect::<Vec<_>>());
        assert!(map_in_order(100, 4, |i| if i == 63 { Err(anyhow!("no")) } else { Ok(i) }, |_, _| Ok(())).is_err());
        made.store(0, Ordering::SeqCst);
        let r = map_in_order(1000, 4, |_| Ok(made.fetch_add(1, Ordering::SeqCst)), |i, _| if i == 3 { Err(anyhow!("full")) } else { Ok(()) });
        assert!(r.is_err() && made.load(Ordering::SeqCst) < 100);
        map_in_order(0, 4, |_| Ok(()), |_, _| Ok(()))
    }

    #[test]
    fn a_safetensors_table_reads_and_quantizes_like_the_whole_tensor() -> Result<()> {
        let dev = Device::Cpu;
        let path = std::env::temp_dir().join(format!("llm_st_table_{}.safetensors", std::process::id()));
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let table = Tensor::randn(0f32, 1.0, (50, 64), &dev)?.to_dtype(dt)?;
            let tensors = HashMap::from([("t", table.clone()), ("copy", table.copy()?), ("other", (&table + 1.0)?), ("ids", Tensor::zeros((4, 4), DType::U32, &dev)?)]);
            candle_core::safetensors::save(&tensors, &path)?;
            let map = Arc::new(SafetensorsMap::open(&[path.clone()], |_| true)?);
            assert!(map.same_tensor("t", "copy")? && !map.same_tensor("t", "other")? && !map.same_tensor("t", "ids")?);
            assert!(HostTable::from_safetensors(&map, "ids")?.is_none());
            let t = HostTable::from_safetensors(&map, "t")?.ok_or_else(|| anyhow!("not a table"))?;
            let ids = [49u32, 0, 7, 7];
            let want = table.to_dtype(DType::F32)?;
            assert_eq!(t.rows(&ids)?.to_vec2::<f32>()?, want.index_select(&Tensor::new(&ids, &dev)?, 0)?.to_vec2::<f32>()?);
            assert!(t.rows(&[50]).is_err());
            let (a, b) = (t.quantize(GgmlDType::Q8_0)?, llm_kernel::linear::quantize_dense(&table, GgmlDType::Q8_0)?);
            let bytes = |q: Option<QTensor>| -> Result<Vec<u8>> { Ok(q.ok_or_else(|| anyhow!("not blocks"))?.data()?.to_vec()) };
            assert!(bytes(a)? == bytes(b)?);
        }
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
