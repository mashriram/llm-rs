use memmap2::{Mmap, MmapOptions};
use std::fs::File;
use std::path::Path;
use std::collections::HashMap;
use anyhow::{Result, anyhow, bail, Context};
use candle_core::quantized::GgmlDType;

use super::gguf_blocks::{BlockFormat, Formats};
use crate::types::WeightDtype;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

pub struct TensorView<'a> {
    pub data: &'a [u8],
    pub shape: Vec<usize>,
    pub dtype: WeightDtype,
}

/// Upper bound on any file-derived count (metadata KV pairs, array elements,
/// tensor count, tensor dimensionality). GGUF headers store these as untrusted
/// u32/u64 values read straight from the file; without a sanity cap, a
/// corrupt or malicious file can make us `Vec::with_capacity(huge_number)`
/// and OOM/DoS before any real validation happens. 10 million is generous for
/// any legitimate model file (a 10M-dim tensor axis or 10M metadata KVs would
/// already be nonsensical) while still being cheap to check.
const MAX_REASONABLE_COUNT: u64 = 10_000_000;

/// Cap on nested `GgufValue::Array` recursion depth. GGUF arrays can (per
/// spec) contain arrays of arrays; without a depth cap, a crafted file could
/// force unbounded recursion (stack overflow) via deeply nested empty arrays.
const MAX_ARRAY_NESTING_DEPTH: u32 = 32;

/// Byte offset (to end-of-file, matching this loader's original slicing
/// behavior) + parsed metadata for one tensor, relative to `GgufFile`'s mmap.
/// Storing an offset instead of a borrowed slice avoids a self-referential
/// struct: `tensor()` slices `&self._mmap` on demand, so the returned
/// `TensorView` can never outlive the mmap that backs it — enforced by the
/// borrow checker, no `unsafe` required.
struct StoredTensorMeta {
    offset: usize,
    len: usize,
    shape: Vec<usize>,
    dtype: WeightDtype,
}

/// Number of raw bytes needed to store `elem_count` elements of `dtype`, in
/// GGML's on-disk layout. Used to validate that a declared tensor doesn't
/// claim more data than actually exists between its offset and EOF.
fn dtype_byte_len(dtype: WeightDtype, elem_count: usize) -> Result<usize> {
    const Q_BLOCK_ELEMS: usize = 32;
    match dtype {
        WeightDtype::F32 => Ok(elem_count * 4),
        WeightDtype::F16 | WeightDtype::BF16 => Ok(elem_count * 2),
        WeightDtype::I8 => Ok(elem_count),
        WeightDtype::Q8_0 => {
            // 34 bytes per 32-element block: 2-byte f16 scale + 32 i8 values.
            let blocks = elem_count.div_ceil(Q_BLOCK_ELEMS);
            Ok(blocks * 34)
        }
        WeightDtype::Q4_0 => {
            // 18 bytes per 32-element block: 2-byte f16 scale + 16 bytes of packed 4-bit values.
            let blocks = elem_count.div_ceil(Q_BLOCK_ELEMS);
            Ok(blocks * 18)
        }
        WeightDtype::Q4_K => bail!("Q4_K byte-length validation not implemented in this loader"),
    }
}

pub struct GgufFile {
    _mmap: Mmap,
    pub metadata: HashMap<String, GgufValue>,
    tensor_meta: HashMap<String, StoredTensorMeta>,
}

impl GgufFile {
    /// Borrow one tensor's data directly from the mmap. The returned
    /// `TensorView<'_>` cannot outlive `self`, so it's impossible to hold a
    /// dangling reference after the file (and its mmap) is dropped.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let meta = self.tensor_meta.get(name)?;
        Some(TensorView {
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

// GGUF Value Types
const GGUF_VALUE_TYPE_UINT8: u32 = 0;
const GGUF_VALUE_TYPE_INT8: u32 = 1;
const GGUF_VALUE_TYPE_UINT16: u32 = 2;
const GGUF_VALUE_TYPE_INT16: u32 = 3;
const GGUF_VALUE_TYPE_UINT32: u32 = 4;
const GGUF_VALUE_TYPE_INT32: u32 = 5;
const GGUF_VALUE_TYPE_FLOAT32: u32 = 6;
const GGUF_VALUE_TYPE_BOOL: u32 = 7;
const GGUF_VALUE_TYPE_STRING: u32 = 8;
const GGUF_VALUE_TYPE_ARRAY: u32 = 9;
const GGUF_VALUE_TYPE_UINT64: u32 = 10;
const GGUF_VALUE_TYPE_INT64: u32 = 11;
const GGUF_VALUE_TYPE_FLOAT64: u32 = 12;

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u32(&mut self) -> Result<u32> {
        if self.pos + 4 > self.data.len() {
            bail!("Unexpected EOF reading u32");
        }
        let val = u32::from_le_bytes(
            self.data[self.pos..self.pos+4]
                .try_into()
                .map_err(|_| anyhow!("GGUF truncated at offset {}: expected 4 bytes for u32", self.pos))?
        );
        self.pos += 4;
        Ok(val)
    }

    fn read_u64(&mut self) -> Result<u64> {
        if self.pos + 8 > self.data.len() {
            bail!("Unexpected EOF reading u64");
        }
        let val = u64::from_le_bytes(
            self.data[self.pos..self.pos+8]
                .try_into()
                .map_err(|_| anyhow!("GGUF truncated at offset {}: expected 8 bytes for u64", self.pos))?
        );
        self.pos += 8;
        Ok(val)
    }

    fn read_f32(&mut self) -> Result<f32> {
        if self.pos + 4 > self.data.len() {
            bail!("Unexpected EOF reading f32");
        }
        let val = f32::from_le_bytes(
            self.data[self.pos..self.pos+4]
                .try_into()
                .map_err(|_| anyhow!("GGUF truncated at offset {}: expected 4 bytes for f32", self.pos))?
        );
        self.pos += 4;
        Ok(val)
    }

    fn read_f64(&mut self) -> Result<f64> {
        if self.pos + 8 > self.data.len() {
            bail!("Unexpected EOF reading f64");
        }
        let val = f64::from_le_bytes(
            self.data[self.pos..self.pos+8]
                .try_into()
                .map_err(|_| anyhow!("GGUF truncated at offset {}: expected 8 bytes for f64", self.pos))?
        );
        self.pos += 8;
        Ok(val)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.pos + len > self.data.len() {
            bail!("Unexpected EOF reading bytes of length {}", len);
        }
        let val = &self.data[self.pos..self.pos+len];
        self.pos += len;
        Ok(val)
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| anyhow!("Invalid UTF-8 string: {}", e))
    }

    fn read_value(&mut self, value_type: u32) -> Result<GgufValue> {
        self.read_value_depth(value_type, 0)
    }

    fn read_value_depth(&mut self, value_type: u32, depth: u32) -> Result<GgufValue> {
        if depth > MAX_ARRAY_NESTING_DEPTH {
            bail!(
                "GGUF array nesting depth {} exceeds max {} — corrupt/malicious file",
                depth, MAX_ARRAY_NESTING_DEPTH
            );
        }
        match value_type {
            GGUF_VALUE_TYPE_UINT8 => Ok(GgufValue::U8(self.read_bytes(1)?[0])),
            GGUF_VALUE_TYPE_INT8 => Ok(GgufValue::I8(self.read_bytes(1)?[0] as i8)),
            GGUF_VALUE_TYPE_UINT16 => {
                let b = self.read_bytes(2)?;
                Ok(GgufValue::U16(u16::from_le_bytes(
                    b.try_into().map_err(|_| anyhow!("GGUF: invalid u16 bytes"))?
                )))
            }
            GGUF_VALUE_TYPE_INT16 => {
                let b = self.read_bytes(2)?;
                Ok(GgufValue::I16(i16::from_le_bytes(
                    b.try_into().map_err(|_| anyhow!("GGUF: invalid i16 bytes"))?
                )))
            }
            GGUF_VALUE_TYPE_UINT32 => Ok(GgufValue::U32(self.read_u32()?)),
            GGUF_VALUE_TYPE_INT32 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            GGUF_VALUE_TYPE_FLOAT32 => Ok(GgufValue::F32(self.read_f32()?)),
            GGUF_VALUE_TYPE_BOOL => Ok(GgufValue::Bool(self.read_bytes(1)?[0] != 0)),
            GGUF_VALUE_TYPE_STRING => Ok(GgufValue::String(self.read_string()?)),
            GGUF_VALUE_TYPE_ARRAY => {
                let item_type = self.read_u32()?;
                let len = self.read_u64()?;
                if len > MAX_REASONABLE_COUNT {
                    bail!(
                        "GGUF array length {} exceeds sanity bound {} — corrupt/malicious file",
                        len, MAX_REASONABLE_COUNT
                    );
                }
                let len = len as usize;
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_value_depth(item_type, depth + 1)?);
                }
                Ok(GgufValue::Array(items))
            }
            GGUF_VALUE_TYPE_UINT64 => Ok(GgufValue::U64(self.read_u64()?)),
            GGUF_VALUE_TYPE_INT64 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            GGUF_VALUE_TYPE_FLOAT64 => Ok(GgufValue::F64(self.read_f64()?)),
            _ => bail!("Unknown GGUF value type: {}", value_type),
        }
    }
}

pub fn load_gguf(path: &Path) -> Result<GgufFile> {
    let file = File::open(path)?;
    // SAFETY: memory-mapping a file is unsafe because the mapping becomes invalid
    // (and any read is UB / may SIGBUS) if the underlying file is truncated or
    // otherwise modified by another process while it is mapped. We accept this
    // standard mmap caveat here: `path` is expected to be a stable model weights
    // file that is not concurrently written to while the engine is loading it.
    let mmap = unsafe { MmapOptions::new().map(&file)? };

    let data_slice: &[u8] = &mmap;
    let mut r = Reader::new(data_slice);

    // 1. Magic
    let magic = r.read_bytes(4)?;
    if magic != b"GGUF" {
        bail!("Invalid GGUF magic header");
    }

    // 2. Version
    let version = r.read_u32()?;
    if version != 2 && version != 3 {
        bail!("Unsupported GGUF version: {}", version);
    }

    // 3. Counts
    let tensor_count_raw = r.read_u64()?;
    let metadata_kv_count_raw = r.read_u64()?;
    if tensor_count_raw > MAX_REASONABLE_COUNT {
        bail!(
            "GGUF tensor_count {} exceeds sanity bound {} — corrupt/malicious file",
            tensor_count_raw, MAX_REASONABLE_COUNT
        );
    }
    if metadata_kv_count_raw > MAX_REASONABLE_COUNT {
        bail!(
            "GGUF metadata_kv_count {} exceeds sanity bound {} — corrupt/malicious file",
            metadata_kv_count_raw, MAX_REASONABLE_COUNT
        );
    }
    let tensor_count = tensor_count_raw as usize;
    let metadata_kv_count = metadata_kv_count_raw as usize;

    // 4. Metadata
    let mut metadata = HashMap::new();
    for _ in 0..metadata_kv_count {
        let key = r.read_string()?;
        let value_type = r.read_u32()?;
        let value = r.read_value(value_type)?;
        metadata.insert(key, value);
    }

    // 5. Tensor Infos
    struct TempTensorInfo {
        name: String,
        shape: Vec<usize>,
        dtype: WeightDtype,
        offset: u64,
    }

    let mut temp_tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = r.read_string()?;
        let ndim_raw = r.read_u32()?;
        if ndim_raw as u64 > MAX_REASONABLE_COUNT {
            bail!(
                "GGUF tensor {:?} has ndim {} exceeding sanity bound {} — corrupt/malicious file",
                name, ndim_raw, MAX_REASONABLE_COUNT
            );
        }
        let ndim = ndim_raw as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(r.read_u64()? as usize);
        }
        
        let ggml_type = r.read_u32()?;
        let dtype = match ggml_type {
            0 => WeightDtype::F32,
            1 => WeightDtype::F16,
            // 2 = Q4_0, 3 = Q4_1, etc.
            2 => WeightDtype::Q4_0,
            8 => WeightDtype::Q8_0,
            // Only F32, F16, Q4_0, Q8_0 are supported today. Silently reinterpreting
            // an unrecognized GGML quant type as Q4_K would misread the raw tensor
            // bytes with the wrong block layout/scale format, corrupting weights
            // without any indication something went wrong — so we reject it instead.
            other => bail!(
                "Unsupported GGML tensor type {} for tensor {:?}: only F32(0), F16(1), Q4_0(2), Q8_0(8) are supported",
                other, name
            ),
        };

        let offset = r.read_u64()?;
        temp_tensors.push(TempTensorInfo { name, shape, dtype, offset });
    }

    // 6. Data Section Alignment
    let alignment = match metadata.get("general.alignment") {
        Some(GgufValue::U32(align)) => *align as usize,
        Some(GgufValue::U8(align)) => *align as usize,
        Some(GgufValue::I32(align)) => *align as usize,
        _ => 32, // default alignment
    };
    // `general.alignment: 0` (or a negative i32 that lands on 0) would divide-by-zero
    // in the padding computation below — reject it explicitly instead of panicking.
    if alignment == 0 {
        bail!("GGUF general.alignment is 0 — corrupt/malicious file (alignment must be nonzero)");
    }

    let header_size = r.pos;
    let padding = (alignment - (header_size % alignment)) % alignment;
    let data_section_start = header_size + padding;

    // Bounds-check every tensor's start offset AND declared byte length up
    // front — a corrupt/truncated GGUF file with an out-of-range offset or a
    // tensor whose (shape, dtype) claims more bytes than exist between its
    // offset and EOF must fail loudly here, not panic/read-out-of-bounds
    // later on first access via `tensor()`.
    let mut tensor_meta = HashMap::new();
    for t in temp_tensors {
        let tensor_start = usize::try_from(t.offset).ok().and_then(|o| o.checked_add(data_section_start)).unwrap_or(usize::MAX);
        if tensor_start > data_slice.len() {
            bail!(
                "GGUF tensor {:?} offset {} exceeds file length {}: file is truncated or corrupt",
                t.name, tensor_start, data_slice.len()
            );
        }

        let elem_count = t
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|n| n.checked_mul(4).is_some())
            .ok_or_else(|| anyhow::anyhow!("GGUF tensor {:?} has the impossible shape {:?}: file is corrupt", t.name, t.shape))?;
        let byte_len = dtype_byte_len(t.dtype, elem_count)
            .with_context(|| format!("tensor {:?}", t.name))?;
        if byte_len > data_slice.len() - tensor_start {
            bail!(
                "GGUF tensor {:?} declares {} bytes (shape {:?}, dtype {:?}) starting at offset \
                 {}, but the file only has {} bytes remaining: file is truncated or corrupt",
                t.name, byte_len, t.shape, t.dtype, tensor_start, data_slice.len() - tensor_start
            );
        }

        // Silently overwriting a duplicate tensor name would leave `tensor_meta`
        // pointing at whichever of the two entries won the race, hiding a
        // malformed/ambiguous file instead of failing loudly.
        if tensor_meta.contains_key(&t.name) {
            bail!("GGUF file declares tensor {:?} more than once", t.name);
        }

        tensor_meta.insert(t.name, StoredTensorMeta {
            offset: tensor_start,
            len: byte_len,
            shape: t.shape,
            dtype: t.dtype,
        });
    }

    Ok(GgufFile {
        _mmap: mmap,
        metadata,
        tensor_meta,
    })
}

/// Reads a GGUF header through candle. Every candle-based GGUF load goes
/// through here, so all of them accept the same files.
///
/// Some writers (current `llama-quantize`) store every tensor with four
/// dimensions, padding with 1s. When the whole file is written that way the
/// padding is dropped; otherwise shapes are left exactly as stored, so a real
/// 4-D tensor (a vision patch convolution) next to normal ones is untouched.
pub fn read_content<R: std::io::Read + std::io::Seek>(
    r: &mut R,
) -> candle_core::Result<candle_core::quantized::gguf_file::Content> {
    check_alignment(r)?;
    let mut c = candle_core::quantized::gguf_file::Content::read(r)?;
    if c.tensor_infos.values().all(|t| t.shape.rank() == 4) {
        for t in c.tensor_infos.values_mut() {
            t.shape = unpadded(t.shape.dims()).into();
        }
    }
    Ok(c)
}

/// The header at the start of `file`, and which tensors are stored in a format
/// candle has no type for. Those are listed with the type they are kept in.
pub fn read_header(file: &[u8]) -> Result<(candle_core::quantized::gguf_file::Content, Formats)> {
    let mut formats = Formats::new();
    let mut r = std::io::Cursor::new(file);
    // A header that cannot be followed is left for candle to report.
    let types = stored_types(&mut r).unwrap_or_default();
    let end = r.position() as usize;
    let mut patches = Vec::new();
    for t in types {
        if let Some(f) = BlockFormat::of(t.id) {
            let kept = match f.kept_as(t.cols) {
                GgmlDType::F16 => 1u32,
                GgmlDType::Q8_0 => 8,
                GgmlDType::Q5K => 13,
                GgmlDType::Q6K => 14,
                other => bail!("{}: no type number for {other:?}", t.name),
            };
            patches.push((t.at, kept));
            formats.insert(t.name, f);
        } else if !matches!(t.id, 0..=3 | 6..=15 | 30) {
            bail!("{} is stored as GGUF type {}, which cannot be read", t.name, t.id);
        }
    }
    if patches.is_empty() {
        return Ok((read_content(&mut std::io::Cursor::new(file))?, formats));
    }
    let mut header = file[..end].to_vec();
    for (at, kept) in patches {
        header[at..at + 4].copy_from_slice(&kept.to_le_bytes());
    }
    Ok((read_content(&mut std::io::Cursor::new(header))?, formats))
}

struct StoredType {
    name: String,
    /// ggml's number of the type, and where in the file it is.
    id: u32,
    at: usize,
    /// Values in a row.
    cols: usize,
}

fn stored_types(r: &mut std::io::Cursor<&[u8]>) -> std::io::Result<Vec<StoredType>> {
    skip(r, 8)?;
    let tensors = int(r, 8)?.min(MAX_REASONABLE_COUNT);
    r.set_position(0);
    if !walk_metadata(r, |_, _| {})? {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for _ in 0..tensors {
        let len = int(r, 8)?;
        // Reading less than it says would take the rest for something else.
        if len > 1 << 16 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let mut name = vec![0; len as usize];
        std::io::Read::read_exact(r, &mut name)?;
        let dims = int(r, 4)?;
        if dims > 8 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let dims = (0..dims).map(|_| int(r, 8)).collect::<std::io::Result<Vec<_>>>()?;
        let at = r.position() as usize;
        let id = int(r, 4)? as u32;
        skip(r, 8)?;
        out.push(StoredType { name: String::from_utf8_lossy(&name).into_owned(), id, at, cols: dims.first().copied().unwrap_or(1) as usize });
    }
    Ok(out)
}

/// Fails on a `general.alignment` candle would divide by zero with, or place
/// the tensors out of the file. A header that cannot be followed is left for
/// candle to report.
fn check_alignment<R: std::io::Read + std::io::Seek>(r: &mut R) -> candle_core::Result<()> {
    let start = r.stream_position()?;
    let mut declared = None;
    let _ = walk_metadata(r, |key, value| {
        if key == b"general.alignment" {
            declared = Some(value);
        }
    });
    r.seek(std::io::SeekFrom::Start(start))?;
    match declared {
        Some(a) if !a.is_power_of_two() || a > 1 << 20 => {
            candle_core::bail!("GGUF general.alignment is {a}: corrupt file (it is a power of two)")
        }
        _ => Ok(()),
    }
}

fn int<R: std::io::Read>(r: &mut R, bytes: usize) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b[..bytes])?;
    Ok(u64::from_le_bytes(b))
}

fn skip<R: std::io::Seek>(r: &mut R, bytes: u64) -> std::io::Result<()> {
    let bytes = i64::try_from(bytes).map_err(|_| std::io::ErrorKind::InvalidData)?;
    r.seek(std::io::SeekFrom::Current(bytes)).map(|_| ())
}

/// Goes over the metadata, from the file's first byte to the first tensor's
/// description, and gives every whole number to `number`. `false`: it holds
/// something unknown and the walk ended there.
fn walk_metadata<R: std::io::Read + std::io::Seek>(r: &mut R, mut number: impl FnMut(&[u8], u64)) -> std::io::Result<bool> {
    // Bytes of a value of fixed size.
    let size = |kind: u32| match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    skip(r, 16)?; // magic, version, tensor count
    for _ in 0..int(r, 8)?.min(MAX_REASONABLE_COUNT) {
        let len = int(r, 8)? as usize;
        if len > 1 << 16 {
            return Ok(false);
        }
        let mut key = vec![0; len];
        r.read_exact(&mut key)?;
        let kind = int(r, 4)? as u32;
        match (size(kind), kind) {
            (Some(n), 0..=5 | 10 | 11) => number(&key, int(r, n)?),
            (Some(n), _) => skip(r, n as u64)?,
            (None, GGUF_VALUE_TYPE_STRING) => {
                let len = int(r, 8)?;
                skip(r, len)?;
            }
            (None, GGUF_VALUE_TYPE_ARRAY) => {
                let (item, len) = (int(r, 4)? as u32, int(r, 8)?);
                match size(item) {
                    Some(n) => skip(r, len.saturating_mul(n as u64))?,
                    None if item == GGUF_VALUE_TYPE_STRING => {
                        for _ in 0..len {
                            let len = int(r, 8)?;
                            skip(r, len)?;
                        }
                    }
                    None => return Ok(false),
                }
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// `dims` (outermost first) without its leading 1s, keeping at least one.
fn unpadded(dims: &[usize]) -> Vec<usize> {
    let skip = dims.iter().take_while(|&&d| d == 1).count().min(dims.len().saturating_sub(1));
    dims[skip..].to_vec()
}

#[cfg(test)]
mod content_tests {
    use super::*;
    use candle_core::quantized::{gguf_file, QTensor};
    use candle_core::{DType, Device, Tensor};

    fn shapes(tensors: &[(&str, &[usize])]) -> Result<HashMap<String, Vec<usize>>> {
        let q = tensors
            .iter()
            .map(|(n, d)| Ok((*n, QTensor::quantize(&Tensor::zeros(*d, DType::F32, &Device::Cpu)?, GgmlDType::F32)?)))
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<_> = q.iter().map(|(n, t)| (*n, t)).collect();
        let mut f = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut f, &[], &refs)?;
        f.set_position(0);
        Ok(read_content(&mut f)?.tensor_infos.into_iter().map(|(n, t)| (n, t.shape.dims().to_vec())).collect())
    }

    #[test]
    fn a_bad_alignment_is_an_error() -> Result<()> {
        let t = QTensor::quantize(&Tensor::zeros(8, DType::F32, &Device::Cpu)?, GgmlDType::F32)?;
        for (align, ok) in [(0, false), (24, false), (32, true), (u32::MAX, false)] {
            let mut f = std::io::Cursor::new(Vec::new());
            let (words, align) = (gguf_file::Value::Array(vec![gguf_file::Value::String("a".into()); 3]), gguf_file::Value::U32(align));
            let meta = [("general.name", &gguf_file::Value::String("x".into())), ("tokens", &words), ("general.alignment", &align)];
            gguf_file::write(&mut f, &meta, &[("t", &t)])?;
            f.set_position(0);
            assert_eq!(read_content(&mut f).is_ok(), ok, "{align:?}");
        }
        Ok(())
    }

    #[test]
    fn padding_is_dropped_only_when_the_whole_file_is_padded() -> Result<()> {
        let s = shapes(&[("norm", &[1, 1, 1, 8]), ("w", &[1, 1, 4, 8]), ("one", &[1, 1, 1, 1])])?;
        assert_eq!((&s["norm"][..], &s["w"][..], &s["one"][..]), (&[8][..], &[4, 8][..], &[1][..]));
        let s = shapes(&[("norm", &[8]), ("conv", &[1, 3, 2, 2])])?;
        assert_eq!((&s["norm"][..], &s["conv"][..]), (&[8][..], &[1, 3, 2, 2][..]));
        Ok(())
    }
}
