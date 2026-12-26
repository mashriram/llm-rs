//! A safetensors checkpoint mapped into memory, one file or many: names and
//! shapes known up front, each tensor read only when it is asked for.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use super::compressed_tensors::fp8_e4m3_values;

struct Entry {
    file: usize,
    start: usize,
    len: usize,
    shape: Vec<usize>,
    dtype: Dtype,
}

pub struct SafetensorsMap {
    files: Vec<(PathBuf, Mmap)>,
    entries: HashMap<String, Entry>,
}

impl SafetensorsMap {
    /// Maps `paths` and lists the tensors whose name `keep` accepts.
    pub fn open(paths: &[PathBuf], keep: impl Fn(&str) -> bool) -> Result<Self> {
        let mut files = Vec::with_capacity(paths.len());
        let mut entries = HashMap::new();
        for (i, path) in paths.iter().enumerate() {
            let file = std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
            // SAFETY: a mapping turns invalid if the file is truncated while it
            // is in use. Model files are not rewritten during a load; replacing
            // one by renaming a new file over it is safe.
            let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("cannot map {}", path.display()))?;
            let st = SafeTensors::deserialize(&mmap)
                .map_err(|e| anyhow!("{} is not a valid safetensors file: {e}", path.display()))?;
            for (name, view) in st.tensors() {
                if keep(&name) {
                    let data = view.data();
                    let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
                    let e = Entry { file: i, start, len: data.len(), shape: view.shape().to_vec(), dtype: view.dtype() };
                    if let Some(old) = entries.insert(name.clone(), e) {
                        bail!("tensor {name} is in both {} and {}", paths[old.file].display(), path.display());
                    }
                }
            }
            files.push((path.clone(), mmap));
        }
        Ok(Self { files, entries })
    }

    /// Bytes of the listed tensors, and of the whole files.
    pub fn sizes(&self) -> (u64, u64) {
        let listed = self.entries.values().map(|e| e.len as u64).sum();
        (listed, self.files.iter().map(|(_, m)| m.len() as u64).sum())
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| &e.shape[..])
    }

    pub fn dtype(&self, name: &str) -> Option<Dtype> {
        self.entries.get(name).map(|e| e.dtype)
    }

    /// Drops `prefix` from every name that starts with it, putting `with` in
    /// its place.
    pub fn replace_prefix(&mut self, prefix: &str, with: &str) {
        let old: Vec<String> = self.entries.keys().filter(|k| k.starts_with(prefix)).cloned().collect();
        for name in old {
            if let Some(e) = self.entries.remove(&name) {
                self.entries.insert(format!("{with}{}", &name[prefix.len()..]), e);
            }
        }
    }

    /// The tensor on the host in the type it is stored in, with
    /// exceptions: FP8 becomes F32, I8 becomes I64, and I32 (packed codes) the
    /// same bits as U32.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        self.get(name)?.ok_or_else(|| anyhow!("the checkpoint has no tensor {name}"))
    }

    fn bytes(&self, name: &str, e: &Entry) -> Result<&[u8]> {
        let (path, mmap) = &self.files[e.file];
        mmap.get(e.start..e.start + e.len).ok_or_else(|| anyhow!("{}: {name} lies outside the file", path.display()))
    }

    /// `(shape, bytes)` as stored.
    pub fn raw(&self, name: &str) -> Option<(&[usize], &[u8])> {
        let e = self.entries.get(name)?;
        Some((&e.shape, self.bytes(name, e).ok()?))
    }

    /// `(type, shape, bytes)` in the file, or `None` for a tensor that is
    /// missing or not of 16- or 32-bit floats.
    pub fn raw_float(&self, name: &str) -> Result<Option<(GgmlDType, &[usize], &[u8])>> {
        let Some(e) = self.entries.get(name) else { return Ok(None) };
        let dtype = match e.dtype {
            Dtype::F16 => GgmlDType::F16,
            Dtype::BF16 => GgmlDType::BF16,
            Dtype::F32 => GgmlDType::F32,
            _ => return Ok(None),
        };
        Ok(Some((dtype, &e.shape, self.bytes(name, e)?)))
    }

    /// `(shape, bytes)` of an FP8 (E4M3) matrix.
    pub fn raw_fp8(&self, name: &str) -> Result<Option<(&[usize], &[u8])>> {
        match self.entries.get(name) {
            Some(e) if e.dtype == Dtype::F8_E4M3 => Ok(Some((&e.shape, self.bytes(name, e)?))),
            _ => Ok(None),
        }
    }

    /// Whether two tensors hold the same values, judged by their type, shape
    /// and up to 256 pages spread over their bytes: a check of what a
    /// config declares, not a proof.
    pub fn same_tensor(&self, a: &str, b: &str) -> Result<bool> {
        let (Some(x), Some(y)) = (self.entries.get(a), self.entries.get(b)) else { return Ok(false) };
        if x.dtype != y.dtype || x.shape != y.shape {
            return Ok(false);
        }
        let (x, y) = (self.bytes(a, x)?, self.bytes(b, y)?);
        const PAGE: usize = 4096;
        let step = (x.len() / PAGE / 256).max(1);
        Ok(x.len() == y.len() && x.chunks(PAGE).zip(y.chunks(PAGE)).step_by(step).all(|(p, q)| p == q))
    }

    /// [`Self::tensor`], or `None` when there is none of that name.
    pub fn get(&self, name: &str) -> Result<Option<Tensor>> {
        let Some(e) = self.entries.get(name) else { return Ok(None) };
        let path = &self.files[e.file].0;
        let data = self.bytes(name, e)?;
        let dtype = match e.dtype {
            Dtype::F8_E4M3 => {
                let table = fp8_e4m3_values();
                let v: Vec<f32> = data.iter().map(|&b| table[b as usize]).collect();
                return Ok(Some(Tensor::from_vec(v, &e.shape[..], &Device::Cpu)?));
            }
            Dtype::I8 => {
                let v: Vec<i64> = data.iter().map(|&b| i64::from(b as i8)).collect();
                return Ok(Some(Tensor::from_vec(v, &e.shape[..], &Device::Cpu)?));
            }
            Dtype::BOOL | Dtype::U8 => DType::U8,
            Dtype::I32 | Dtype::U32 => DType::U32,
            Dtype::I64 => DType::I64,
            Dtype::F16 => DType::F16,
            Dtype::BF16 => DType::BF16,
            Dtype::F32 => DType::F32,
            Dtype::F64 => DType::F64,
            other => bail!("{}: {name} has type {other:?}, which is not supported", path.display()),
        };
        let t = Tensor::from_raw_buffer(data, dtype, &e.shape, &Device::Cpu).with_context(|| format!("cannot read {name}"))?;
        Ok(Some(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_tensors_by_new_name_and_refuses_a_cut_file() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("llm_st_map_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("m.safetensors");
        let t = Tensor::arange(0f32, 24.0, &Device::Cpu)?.reshape((4, 6))?;
        let all: HashMap<String, Tensor> =
            [("language_model.a".to_string(), t.clone()), ("vision.b".to_string(), t.clone())].into_iter().collect();
        candle_core::safetensors::save(&all, &path)?;
        let mut m = SafetensorsMap::open(std::slice::from_ref(&path), |n| !n.starts_with("vision"))?;
        m.replace_prefix("language_model.", "");
        assert!(m.contains("a") && !m.contains("vision.b") && !m.contains("language_model.a"));
        assert_eq!(m.shape("a"), Some(&[4usize, 6][..]));
        assert_eq!(m.tensor("a")?.to_vec2::<f32>()?, t.to_vec2::<f32>()?);
        assert!(m.tensor("b").is_err() && m.get("b")?.is_none());

        let bytes = std::fs::read(&path)?;
        for cut in [0, 5, 40, bytes.len() - 1] {
            let p = dir.join("cut.safetensors");
            std::fs::write(&p, &bytes[..cut])?;
            assert!(SafetensorsMap::open(&[p], |_| true).is_err(), "cut at {cut}");
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
