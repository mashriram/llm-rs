//! A GGUF model mapped into memory: the header parsed once, tensors copied
//! straight from the mapping to where they run, and lookup tables read in
//! place. A model split into several files reads like one.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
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

/// One mapped file.
struct Part {
    mmap: Mmap,
    path: PathBuf,
    /// Where it begins if all files are laid end to end.
    start: u64,
}

pub struct GgufMap {
    parts: Vec<Arc<Part>>,
    /// The first file's metadata and the tensors of all. Tensor offsets count
    /// from the beginning of the first file, over all of them.
    pub content: gguf_file::Content,
}

/// `name` taken apart if it is `FRONT-00002-of-00005.gguf`, one file of a
/// split model: the front, its number from 1, and how many there are.
pub fn split_name(name: &str) -> Option<(&str, usize, usize)> {
    let (front, count) = name.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (front, number) = front.rsplit_once('-')?;
    let digits = |s: &str| (s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().ok()).flatten();
    let (number, count) = (digits(number)?, digits(count)?);
    (1..=count).contains(&number).then_some((front, number, count))
}

/// All files of the split model that `path` is one of, in order.
fn split_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let (front, _, count) = split_name(path.file_name()?.to_str()?)?;
    Some((1..=count).map(|n| path.with_file_name(format!("{front}-{n:05}-of-{count:05}.gguf"))).collect())
}

/// A whole number in the metadata, whatever its type.
fn number(content: &gguf_file::Content, key: &str) -> Option<usize> {
    use gguf_file::Value::*;
    Some(match *content.metadata.get(key)? {
        U8(v) => v.into(),
        U16(v) => v.into(),
        U32(v) => v as usize,
        U64(v) => v.try_into().ok()?,
        I8(v) => v.try_into().ok()?,
        I16(v) => v.try_into().ok()?,
        I32(v) => v.try_into().ok()?,
        I64(v) => v.try_into().ok()?,
        _ => return None,
    })
}

fn open_part(path: &Path, start: u64) -> Result<(Part, gguf_file::Content)> {
    let file = File::open(path).with_context(|| format!("Failed to open GGUF file: {path:?}"))?;
    // SAFETY: a mapping turns invalid if the file is truncated while it is
    // in use. Model files are not rewritten while an engine serves them;
    // replacing one by renaming a new file over it is safe.
    let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("Failed to map GGUF file: {path:?}"))?;
    // The parser reads length-prefixed strings one by one: from memory
    // that costs nothing, from a file it is two system calls each.
    let mut content = super::gguf::read_content(&mut std::io::Cursor::new(&mmap[..])).with_context(|| format!("{}", path.display()))?;
    for (name, info) in &mut content.tensor_infos {
        // Checked here, so that no tensor reaches into the next file.
        let at = content.tensor_data_offset.checked_add(info.offset).filter(|&at| at <= mmap.len() as u64);
        info.offset = at.ok_or_else(|| anyhow!("{name} begins after the end of {}: the file is cut off or damaged", path.display()))? + start;
    }
    content.tensor_data_offset = 0;
    Ok((Part { mmap, path: path.to_path_buf(), start }, content))
}

impl GgufMap {
    /// The model at `path`. Of a split model, `path` can be any of its files;
    /// all must be next to it.
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let (part, content) = open_part(path, 0)?;
        let count = number(&content, "split.count").unwrap_or(1);
        if count <= 1 {
            return Ok(Arc::new(Self { parts: vec![Arc::new(part)], content }));
        }
        let paths = split_paths(path).filter(|p| p.len() == count).ok_or_else(|| {
            anyhow!("{} is one of the {count} files of a split model, so its name must end in -00001-of-{count:05}.gguf or the like", path.display())
        })?;
        let missing: Vec<_> = paths.iter().filter(|p| !p.exists()).filter_map(|p| Some(p.file_name()?.to_string_lossy().to_string())).collect();
        if !missing.is_empty() {
            bail!("the model is split into {count} files and {} of them are missing: {}", missing.len(), missing.join(", "));
        }
        drop((part, content));

        let mut parts: Vec<Arc<Part>> = Vec::with_capacity(count);
        let mut whole: Option<gguf_file::Content> = None;
        for (i, path) in paths.iter().enumerate() {
            let start = parts.last().map_or(0, |p| p.start + p.mmap.len() as u64);
            let (part, content) = open_part(path, start)?;
            let is = (number(&content, "split.no"), number(&content, "split.count"));
            if is != (Some(i), Some(count)) {
                bail!("{} is not file {} of {count} of this model, going by what it says inside", path.display(), i + 1);
            }
            parts.push(Arc::new(part));
            match &mut whole {
                None => whole = Some(content),
                Some(all) => {
                    for (name, info) in content.tensor_infos {
                        if all.tensor_infos.insert(name.clone(), info).is_some() {
                            bail!("{name} is in {} and in a file before it: these are not files of one model", path.display());
                        }
                    }
                }
            }
        }
        let content = whole.ok_or_else(|| anyhow!("no files"))?;
        if let Some(want) = number(&content, "split.tensors.count").filter(|&n| n != content.tensor_infos.len()) {
            bail!("the split model should have {want} tensors but its files hold {}", content.tensor_infos.len());
        }
        tracing::info!("{} tensors in {count} files", content.tensor_infos.len());
        Ok(Arc::new(Self { parts, content }))
    }

    /// `(dtype, shape, file, bytes)` of a tensor, checked against the file's size.
    fn find(&self, name: &str) -> Result<(GgmlDType, &[usize], &Arc<Part>, &[u8])> {
        let info = self.content.tensor_infos.get(name).ok_or_else(|| anyhow!("cannot find tensor info for {name}"))?;
        let (elems, block) = (info.shape.elem_count(), info.ggml_dtype.block_size());
        if elems % block != 0 {
            bail!("{name}: {elems} elements are not whole blocks of {block}");
        }
        let len = elems / block * info.ggml_dtype.type_size();
        let at = self.parts.partition_point(|p| p.start <= info.offset).saturating_sub(1);
        let part = self.parts.get(at).ok_or_else(|| anyhow!("{name}: no file"))?;
        let start = (info.offset - part.start) as usize;
        let bytes = start
            .checked_add(len)
            .and_then(|end| part.mmap.get(start..end))
            .ok_or_else(|| anyhow!("{name}: needs {len} bytes at offset {start}, {} has {}", part.path.display(), part.mmap.len()))?;
        Ok((info.ggml_dtype, info.shape.dims(), part, bytes))
    }

    fn raw(&self, name: &str) -> Result<(GgmlDType, &[usize], &[u8])> {
        self.find(name).map(|(dt, dims, _, bytes)| (dt, dims, bytes))
    }

    /// A tensor on `dev`: copied to an accelerator, on the host a view of the
    /// file.
    pub fn tensor(self: &Arc<Self>, name: &str, dev: &Device) -> Result<QTensor> {
        let (dt, dims, part, bytes) = self.find(name)?;
        if dev.is_cpu() {
            let start = bytes.as_ptr() as usize - part.mmap.as_ptr() as usize;
            let owner: Arc<dyn Bytes> = part.clone();
            return weight_view::tensor(&owner, start, dt, dims).with_context(|| format!("Failed to load tensor {name}"));
        }
        qtensor(dt, dims, bytes, dev).with_context(|| format!("Failed to load tensor {name}"))
    }

    /// Lets go of pages already copied to an accelerator. They stay in the
    /// system's file cache, and reading them again brings them back.
    pub fn release_pages(&self) {
        #[cfg(unix)]
        for part in &self.parts {
            // SAFETY: the mapping is read-only and backed by the file, so
            // dropped pages are read from it again on the next access.
            let _ = unsafe { part.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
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

impl Bytes for Part {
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

    /// Metadata and tensors as `llama-gguf-split` lays them out.
    fn write_split(dir: &Path, parts: &[&[(&str, &QTensor)]], tensors: i32) -> Result<Vec<PathBuf>> {
        use gguf_file::Value;
        let count = Value::U16(parts.len() as u16);
        let total = Value::I32(tensors);
        let arch = Value::String("llama".into());
        parts
            .iter()
            .enumerate()
            .map(|(i, part)| {
                let path = dir.join(format!("m-Q8-{:05}-of-{:05}.gguf", i + 1, parts.len()));
                let no = Value::U16(i as u16);
                let mut meta = vec![("split.no", &no), ("split.count", &count), ("split.tensors.count", &total)];
                if i == 0 {
                    meta.push(("general.architecture", &arch));
                }
                gguf_file::write(&mut File::create(&path)?, &meta, part)?;
                Ok(path)
            })
            .collect()
    }

    #[test]
    fn a_split_model_reads_like_one_file() -> Result<()> {
        let dev = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("llm_gguf_split_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let of = |seed: f32| -> Result<QTensor> { Ok(QTensor::quantize(&(Tensor::arange(0f32, 512.0, &dev)?.reshape((2, 256))? + seed as f64)?, GgmlDType::F32)?) };
        let (a, b, c, d) = (of(0.0)?, of(1000.0)?, of(2000.0)?, of(3000.0)?);
        // The first file may hold metadata only.
        let paths = write_split(&dir, &[&[], &[("a", &a), ("b", &b)], &[("c", &c)], &[("d", &d)]], 4)?;
        for path in &paths {
            let map = GgufMap::open(path)?;
            assert!(map.content.metadata.contains_key("general.architecture"), "metadata comes from the first file");
            map.read_ahead(&["a".into(), "d".into()]);
            for (name, want) in [("a", &a), ("b", &b), ("c", &c), ("d", &d)] {
                assert_eq!(map.tensor(name, &dev)?.dequantize(&dev)?.to_vec2::<f32>()?, want.dequantize(&dev)?.to_vec2::<f32>()?);
                let table = HostTable::new(&map, name)?.ok_or_else(|| anyhow!("not a table"))?;
                assert_eq!(table.rows(&[1])?.to_vec2::<f32>()?[0], want.dequantize(&dev)?.to_vec2::<f32>()?[1]);
            }
            // Uploads go in this order, which must be that of the files.
            let mut names: Vec<_> = map.content.tensor_infos.iter().map(|(n, i)| (i.offset, n.as_str())).collect();
            names.sort();
            assert!(names.windows(2).all(|w| w[0].0 < w[1].0) && names[0].1 <= "b" && names[3].1 == "d");
            map.release_pages();
            assert_eq!(map.tensor("c", &dev)?.dequantize(&dev)?.to_vec2::<f32>()?[0][0], 2000.0);
        }
        let refused = |what: &str| GgufMap::open(&paths[0]).err().map(|e| format!("{e:#}")).is_some_and(|e| e.contains(what));
        let third = std::fs::read(&paths[2])?;
        std::fs::write(&paths[2], &third[..third.len() - 100])?;
        assert!(GgufMap::open(&paths[0])?.tensor("c", &dev).is_err(), "a file that is cut off");
        std::fs::copy(&paths[3], &paths[2])?;
        assert!(refused("not file 3 of 4"));
        std::fs::remove_file(&paths[2])?;
        assert!(refused("1 of them are missing: m-Q8-00003-of-00004.gguf"));
        write_split(&dir, &[&[("a", &a)], &[("a", &a)], &[], &[]], 1)?;
        assert!(refused("not files of one model"));
        write_split(&dir, &[&[("a", &a)], &[], &[], &[]], 2)?;
        assert!(refused("should have 2 tensors"));
        std::fs::rename(&paths[0], dir.join("renamed.gguf"))?;
        assert!(GgufMap::open(&dir.join("renamed.gguf")).is_err_and(|e| e.to_string().contains("its name must end in")));
        std::fs::remove_dir_all(&dir)?;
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
