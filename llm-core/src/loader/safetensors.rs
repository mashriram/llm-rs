use std::path::Path;
use std::fs::File;
use std::collections::HashMap;
use anyhow::{Result, anyhow};
use memmap2::{Mmap, MmapOptions};
use safetensors::SafeTensors;
use crate::types::WeightDtype;

/// Byte range + parsed metadata for one tensor, relative to the owning
/// `SafeTensorsFile`'s mmap. Storing offsets instead of a borrowed slice
/// avoids needing a self-referential struct: `tensor()` slices `&self._mmap`
/// on demand, so the returned `SafeTensorView` can never outlive the mmap
/// that backs it — the borrow checker enforces it, no `unsafe` required.
struct StoredTensorMeta {
    offset: usize,
    len: usize,
    shape: Vec<usize>,
    dtype: WeightDtype,
}

pub struct SafeTensorsFile {
    _mmap: Mmap,
    tensor_meta: HashMap<String, StoredTensorMeta>,
}

pub struct SafeTensorView<'a> {
    pub data: &'a [u8],
    pub shape: Vec<usize>,
    pub dtype: WeightDtype,
}

impl SafeTensorsFile {
    /// Borrow one tensor's data directly from the mmap. The returned
    /// `SafeTensorView<'_>` cannot outlive `self`, so it's impossible to hold
    /// a dangling reference after the file (and its mmap) is dropped.
    pub fn tensor(&self, name: &str) -> Option<SafeTensorView<'_>> {
        let meta = self.tensor_meta.get(name)?;
        Some(SafeTensorView {
            data: &self._mmap[meta.offset..meta.offset + meta.len],
            shape: meta.shape.clone(),
            dtype: meta.dtype,
        })
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_meta.contains_key(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_meta.keys().map(|s| s.as_str())
    }
}

pub fn load_safetensors(path: &Path) -> Result<SafeTensorsFile> {
    let file = File::open(path)?;
    // SAFETY: memory-mapping a file is unsafe because the mapping becomes invalid
    // (and any read is UB / may SIGBUS) if the underlying file is truncated or
    // otherwise modified by another process while it is mapped. We accept this
    // standard mmap caveat here: `path` is expected to be a stable model weights
    // file that is not concurrently written to while the engine is loading it.
    let mmap = unsafe { MmapOptions::new().map(&file)? };

    let base_ptr = mmap.as_ptr();
    let data_slice: &[u8] = &mmap;

    // `SafeTensors::deserialize` borrows from `data_slice` for the duration of
    // this function only — we extract plain (offset, len) pairs below instead
    // of keeping the parsed `SafeTensors<'_>` (or any borrow derived from it)
    // alive past this scope, so no lifetime erasure is needed.
    let safetensors = SafeTensors::deserialize(data_slice)
        .map_err(|e| anyhow!("Failed to parse safetensors: {}", e))?;

    let mut tensor_meta = HashMap::new();
    for (name, tensor) in safetensors.tensors() {
        let dtype = match tensor.dtype() {
            safetensors::Dtype::F32 => WeightDtype::F32,
            safetensors::Dtype::F16 => WeightDtype::F16,
            safetensors::Dtype::BF16 => WeightDtype::BF16,
            // Raw SafeTensors I8 is a plain signed-byte tensor with NO embedded
            // per-block scale — it must NOT be mapped to Q8_0, which implies
            // GGML's 34-byte block layout (f16 scale + 32 i8 values). Doing so
            // would silently corrupt weights if ever consumed by a
            // GGML-block-aware dequantizer. Use the distinct `I8` variant instead.
            safetensors::Dtype::I8 => WeightDtype::I8,
            d => return Err(anyhow!("Unsupported SafeTensors dtype: {:?}", d)),
        };

        let data = tensor.data();
        // `data` is a sub-slice of `data_slice` (safetensors::TensorView
        // borrows directly from the buffer passed to `deserialize`), so this
        // pointer-arithmetic offset is in-bounds by construction.
        let offset = (data.as_ptr() as usize) - (base_ptr as usize);

        tensor_meta.insert(name.to_string(), StoredTensorMeta {
            offset,
            len: data.len(),
            shape: tensor.shape().to_vec(),
            dtype,
        });
    }

    Ok(SafeTensorsFile {
        _mmap: mmap,
        tensor_meta,
    })
}

/// The safetensors files of a model directory in name order, or the one file.
pub fn files(path: &Path) -> Result<Vec<std::path::PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut v: Vec<_> = std::fs::read_dir(path)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    v.sort();
    Ok(v)
}

/// Load only the tensors whose names pass `keep`, one at a time, from a
/// memory-mapped `.safetensors` file (or every `.safetensors` file in a
/// directory).
///
/// `candle_core::safetensors::load` reads the WHOLE file into a buffer and
/// then copies every tensor out of it (peak ~2x the file) - for a 10 GB
/// checkpoint that is 20 GB of host RAM, three times over when the text,
/// vision and audio loaders each scan the same file. Here pages are mapped,
/// each kept tensor is copied once, and nothing else is ever materialized.
pub fn load_filtered(
    path: &Path,
    device: &candle_core::Device,
    keep: impl Fn(&str) -> bool,
) -> Result<HashMap<String, candle_core::Tensor>> {
    let mut out = HashMap::new();
    for f in files(path)? {
        // SAFETY: the file is mapped read-only and not modified while mapped;
        // every tensor is copied out (`load`) before the mapping is dropped.
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(&f) }
            .map_err(|e| anyhow!("mmap {}: {e}", f.display()))?;
        for (name, _) in st.tensors() {
            if keep(&name) {
                let t = st.load(&name, device).map_err(|e| anyhow!("{}: tensor {name}: {e}", f.display()))?;
                out.insert(name, t);
            }
        }
    }
    Ok(out)
}

/// Tensors that belong to a separately loaded multimodal tower/projector
/// (loaded by `VisionEncoder` / `AudioEncoder` / an exported graph), so the
/// text-model loader skips them.
/// Bytes of the text model's tensors in one `.safetensors` file, read from
/// its header only (no data touched). Media-tower tensors are excluded: they
/// are loaded by their own encoders, lazily, not with the text weights.
pub fn text_tensor_bytes(path: &std::path::Path) -> std::io::Result<u64> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len);
    if n > 256 << 20 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "safetensors header too large"));
    }
    let mut hdr = vec![0u8; n as usize];
    f.read_exact(&mut hdr)?;
    let v: serde_json::Value = serde_json::from_slice(&hdr).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut total = 0u64;
    if let Some(map) = v.as_object() {
        for (name, info) in map {
            if name == "__metadata__" || is_media_tower_tensor(name) {
                continue;
            }
            if let Some([a, b]) = info.get("data_offsets").and_then(|o| o.as_array()).map(|o| [o.first().and_then(|x| x.as_u64()), o.get(1).and_then(|x| x.as_u64())]) {
                if let (Some(a), Some(b)) = (a, b) {
                    total += b.saturating_sub(a);
                }
            }
        }
    }
    Ok(total)
}

pub fn is_media_tower_tensor(name: &str) -> bool {
    const PARTS: &[&str] = &[
        "vision_tower.", "audio_tower.", "vision_model.", "embed_vision.", "embed_audio.",
        "multi_modal_projector.", "audio_projector.",
    ];
    PARTS.iter().any(|p| name.starts_with(p) || name.contains(&format!(".{p}")))
        || name.starts_with("visual.")
        || name.contains(".visual.")
}
