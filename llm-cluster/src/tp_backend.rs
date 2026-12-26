//! Multi-process tensor parallelism: rank 0 runs the scheduler and HTTP
//! server through [`TpLeader`], which mirrors every backend call to the
//! other ranks ([`run_worker`]) before running it locally. All ranks then
//! execute the same forward pass on their weight shards and meet in the
//! graph's all-reduces; rank 0's logits are the result.

use anyhow::{anyhow, bail, Context, Result};
use llm_core::adapter::AdapterMix;
use llm_core::backend::LlmBackend;
use llm_core::types::{
    BatchInput, BatchOutput, BlockId, KvCacheConfig, MediaInputs, MediaSource, ModelMeta, SampleParams, SeqId,
    TokenId,
};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const CMD_FORWARD: u8 = 1;
const CMD_BEGIN: u8 = 2;
const CMD_CLEAR: u8 = 3;
const CMD_RELEASE: u8 = 4;
const CMD_RELEASE_CACHED: u8 = 5;
const CMD_SHUTDOWN: u8 = 6;
const CMD_LOAD_ADAPTER: u8 = 7;
const CMD_UNLOAD_ADAPTER: u8 = 8;
const READY: u8 = 0xAA;

// ---- wire format: little-endian, length-prefixed ----

#[derive(Default)]
struct Enc(Vec<u8>);

impl Enc {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.u64(n as u64);
    }
    fn bytes(&mut self, b: &[u8]) {
        self.len(b.len());
        self.0.extend_from_slice(b);
    }
    fn u32s(&mut self, v: &[u32]) {
        self.len(v.len());
        v.iter().for_each(|&x| self.u32(x));
    }
    fn bools(&mut self, v: &[bool]) {
        self.len(v.len());
        v.iter().for_each(|&x| self.u8(x as u8));
    }
    fn media(&mut self, m: &[MediaSource]) {
        self.len(m.len());
        for s in m {
            match s {
                MediaSource::Path(p) => {
                    self.u8(0);
                    self.bytes(p.to_string_lossy().as_bytes());
                }
                MediaSource::Bytes(b) => {
                    self.u8(1);
                    self.bytes(b);
                }
            }
        }
    }
}

struct Dec<'a>(&'a [u8]);

impl Dec<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        if self.0.len() < n {
            bail!("tensor parallel: truncated control message");
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn len(&mut self) -> Result<usize> {
        let n = self.u64()? as usize;
        if n > self.0.len() {
            bail!("tensor parallel: control message length {n} exceeds payload");
        }
        Ok(n)
    }
    fn bytes(&mut self) -> Result<Vec<u8>> {
        let n = self.len()?;
        Ok(self.take(n)?.to_vec())
    }
    fn u32s(&mut self) -> Result<Vec<u32>> {
        let n = self.len()?;
        (0..n).map(|_| self.u32()).collect()
    }
    fn bools(&mut self) -> Result<Vec<bool>> {
        let n = self.len()?;
        (0..n).map(|_| Ok(self.u8()? != 0)).collect()
    }
    fn media(&mut self) -> Result<Vec<MediaSource>> {
        let n = self.len()?;
        (0..n)
            .map(|_| {
                Ok(match self.u8()? {
                    0 => MediaSource::Path(String::from_utf8(self.bytes()?)?.into()),
                    1 => MediaSource::Bytes(self.bytes()?.into()),
                    t => bail!("tensor parallel: bad media tag {t}"),
                })
            })
            .collect()
    }
}

fn encode_batch(e: &mut Enc, b: &BatchInput) {
    e.len(b.seq_ids.len());
    b.seq_ids.iter().for_each(|&s| e.u64(s));
    e.u32s(&b.token_ids);
    e.u32s(&b.cu_seqlens);
    e.len(b.block_tables.len());
    b.block_tables.iter().for_each(|t| e.u32s(t));
    e.bools(&b.is_prefill);
    e.len(b.media.len());
    for m in &b.media {
        e.media(&m.images);
        e.media(&m.audio);
    }
    e.bools(&b.need_logits);
    e.len(b.sampling.len());
    for s in &b.sampling {
        match s {
            None => e.u8(0),
            Some(p) => {
                e.u8(1);
                e.f32(p.temperature);
                e.f32(p.top_p);
                e.u64(p.top_k as u64);
                e.f32(p.repetition_penalty);
                e.u64(p.max_new_tokens as u64);
            }
        }
    }
    e.len(b.penalty_tokens.len());
    b.penalty_tokens.iter().for_each(|t| e.u32s(t));
    e.len(b.adapters.len());
    for a in &b.adapters {
        e.len(a.parts().len());
        for &(id, w) in a.parts() {
            e.u32(id);
            e.f32(w);
        }
    }
}

fn decode_batch(d: &mut Dec<'_>) -> Result<BatchInput> {
    let n = d.len()?;
    let seq_ids = (0..n).map(|_| d.u64()).collect::<Result<Vec<SeqId>>>()?;
    let token_ids = d.u32s()?;
    let cu_seqlens = d.u32s()?;
    let n = d.len()?;
    let block_tables = (0..n).map(|_| d.u32s()).collect::<Result<Vec<Vec<BlockId>>>>()?;
    let is_prefill = d.bools()?;
    let n = d.len()?;
    let media = (0..n)
        .map(|_| Ok(Arc::new(MediaInputs { images: d.media()?, audio: d.media()? })))
        .collect::<Result<Vec<_>>>()?;
    let need_logits = d.bools()?;
    let n = d.len()?;
    let sampling = (0..n)
        .map(|_| {
            Ok(match d.u8()? {
                0 => None,
                _ => Some(SampleParams {
                    temperature: d.f32()?,
                    top_p: d.f32()?,
                    top_k: d.u64()? as usize,
                    repetition_penalty: d.f32()?,
                    max_new_tokens: d.u64()? as usize,
                    ignore_eos: false,
                }),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let n = d.len()?;
    let penalty_tokens = (0..n).map(|_| d.u32s()).collect::<Result<Vec<Vec<TokenId>>>>()?;
    let n = d.len()?;
    let adapters = (0..n)
        .map(|_| {
            let n = d.len()?;
            AdapterMix::new((0..n).map(|_| Ok((d.u32()?, d.f32()?))).collect::<Result<Vec<_>>>()?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(BatchInput {
        seq_ids,
        token_ids,
        cu_seqlens,
        block_tables,
        is_prefill,
        media,
        need_logits,
        sampling,
        penalty_tokens,
        adapters,
    })
}

fn send_msg(s: &mut TcpStream, cmd: u8, payload: &[u8]) -> Result<()> {
    let mut head = [0u8; 9];
    head[0] = cmd;
    head[1..].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    s.write_all(&head)?;
    s.write_all(payload)?;
    Ok(())
}

fn recv_msg(s: &mut TcpStream) -> Result<(u8, Vec<u8>)> {
    let mut head = [0u8; 9];
    s.read_exact(&mut head)?;
    let mut n = [0u8; 8];
    n.copy_from_slice(&head[1..]);
    let n = u64::from_le_bytes(n) as usize;
    if n > (1 << 34) {
        bail!("tensor parallel: control message of {n} bytes refused");
    }
    let mut buf = vec![0u8; n];
    s.read_exact(&mut buf)?;
    Ok((head[0], buf))
}

/// Status reply: empty = ok, otherwise the error text.
fn send_status(s: &mut TcpStream, r: &Result<()>) -> Result<()> {
    let text = match r {
        Ok(()) => String::new(),
        Err(e) => format!("{e:#}"),
    };
    send_msg(s, 0, text.as_bytes())
}

fn recv_status(s: &mut TcpStream, rank: usize) -> Result<()> {
    let (_, body) = recv_msg(s).with_context(|| format!("tensor parallel: rank {rank} stopped responding"))?;
    if body.is_empty() {
        Ok(())
    } else {
        Err(anyhow!("tensor parallel: rank {rank} failed: {}", String::from_utf8_lossy(&body)))
    }
}

/// Rank 0's view of the group: an `LlmBackend` that keeps the other ranks in
/// lockstep with every call the scheduler makes.
pub struct TpLeader {
    inner: Box<dyn LlmBackend>,
    workers: Mutex<Vec<TcpStream>>,
    broken: AtomicBool,
    name: String,
}

impl TpLeader {
    /// Wraps the loaded rank-0 backend; waits until every worker reports its
    /// model loaded (or fails with that worker's load error).
    pub fn new(inner: Box<dyn LlmBackend>, mut workers: Vec<TcpStream>) -> Result<Self> {
        for (i, w) in workers.iter_mut().enumerate() {
            let (tag, body) = recv_msg(w).with_context(|| format!("tensor parallel: rank {} never became ready", i + 1))?;
            if tag != READY {
                bail!("tensor parallel: rank {} failed to load: {}", i + 1, String::from_utf8_lossy(&body));
            }
        }
        let name = format!("{} (tensor parallel x{})", inner.name(), workers.len() + 1);
        Ok(Self { inner, workers: Mutex::new(workers), broken: AtomicBool::new(false), name })
    }

    /// Sends `cmd` to every worker, runs `local`, then collects the workers'
    /// statuses. Any failure breaks the group for good: the ranks may no
    /// longer hold the same state.
    fn mirrored<T>(&self, cmd: u8, payload: &[u8], local: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.broken.load(Ordering::Acquire) {
            bail!("tensor parallel: group is broken by an earlier failure; restart all ranks");
        }
        let mut ws = self.workers.lock().map_err(|_| anyhow!("tensor parallel: worker lock poisoned"))?;
        let res = (|| {
            for w in ws.iter_mut() {
                send_msg(w, cmd, payload)?;
            }
            let out = local();
            let mut status: Result<()> = Ok(());
            for (i, w) in ws.iter_mut().enumerate() {
                if let Err(e) = recv_status(w, i + 1) {
                    if status.is_ok() {
                        status = Err(e);
                    }
                }
            }
            let out = out?;
            status?;
            Ok(out)
        })();
        if res.is_err() {
            self.broken.store(true, Ordering::Release);
        }
        res
    }

    fn mirrored_quiet(&self, cmd: u8, payload: &[u8], local: impl FnOnce()) {
        if let Err(e) = self.mirrored(cmd, payload, || {
            local();
            Ok(())
        }) {
            tracing::error!("{e:#}");
        }
    }
}

impl Drop for TpLeader {
    fn drop(&mut self) {
        if let Ok(mut ws) = self.workers.lock() {
            for w in ws.iter_mut() {
                let _ = send_msg(w, CMD_SHUTDOWN, &[]);
            }
        }
    }
}

impl LlmBackend for TpLeader {
    fn load_weights(&mut self, _path: &Path) -> Result<ModelMeta> {
        bail!("tensor parallel: load each rank's backend before joining the group")
    }

    fn forward_pass(&self, batch: &BatchInput) -> Result<BatchOutput> {
        let mut e = Enc::default();
        encode_batch(&mut e, batch);
        self.mirrored(CMD_FORWARD, &e.0, || self.inner.forward_pass(batch))
    }

    fn sample(&self, logits: &[f32], params: &SampleParams, history: &[TokenId]) -> Result<TokenId> {
        self.inner.sample(logits, params, history)
    }

    fn kv_cache_config(&self) -> KvCacheConfig {
        self.inner.kv_cache_config()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn clear_sequence(&self, seq_id: SeqId) {
        self.mirrored_quiet(CMD_CLEAR, &seq_id.to_le_bytes(), || self.inner.clear_sequence(seq_id));
    }

    fn supports_prefix_reuse(&self) -> bool {
        self.inner.supports_prefix_reuse()
    }

    fn begin_sequence(&self, seq_id: SeqId, cached_tokens: usize) -> Result<()> {
        let mut e = Enc::default();
        e.u64(seq_id);
        e.u64(cached_tokens as u64);
        self.mirrored(CMD_BEGIN, &e.0, || self.inner.begin_sequence(seq_id, cached_tokens))
    }

    fn release_blocks(&self, blocks: &[BlockId]) {
        let mut e = Enc::default();
        e.u32s(blocks);
        self.mirrored_quiet(CMD_RELEASE, &e.0, || self.inner.release_blocks(blocks));
    }

    fn max_running_sequences(&self) -> Option<usize> {
        self.inner.max_running_sequences()
    }

    fn release_cached_memory(&self) {
        self.mirrored_quiet(CMD_RELEASE_CACHED, &[], || self.inner.release_cached_memory());
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        self.inner.eos_token_ids()
    }

    fn supports_adapters(&self) -> bool {
        self.inner.supports_adapters()
    }

    /// Every rank loads the adapter from the same path (shared or copied
    /// file system) and keeps its own shard of it.
    fn load_adapter(&self, id: llm_core::adapter::AdapterId, path: &Path) -> Result<()> {
        let mut e = Enc::default();
        e.u32(id);
        e.bytes(path.to_string_lossy().as_bytes());
        self.mirrored(CMD_LOAD_ADAPTER, &e.0, || self.inner.load_adapter(id, path))
    }

    fn check_adapters(&self, mix: &AdapterMix) -> Result<()> {
        self.inner.check_adapters(mix)
    }

    fn unload_adapter(&self, id: llm_core::adapter::AdapterId) {
        self.mirrored_quiet(CMD_UNLOAD_ADAPTER, &id.to_le_bytes(), || self.inner.unload_adapter(id));
    }
}

/// Worker rank: report the load result, then execute rank 0's commands
/// until it shuts the group down or the connection drops.
pub fn run_worker(backend: Result<Box<dyn LlmBackend>>, mut control: TcpStream) -> Result<()> {
    // An idle server sends nothing for arbitrarily long.
    control.set_read_timeout(None)?;
    let backend = match backend {
        Ok(b) => {
            send_msg(&mut control, READY, &[])?;
            b
        }
        Err(e) => {
            let _ = send_msg(&mut control, 0, format!("{e:#}").as_bytes());
            return Err(e);
        }
    };
    loop {
        let (cmd, body) = match recv_msg(&mut control) {
            Ok(m) => m,
            Err(e) => return Err(e.context("tensor parallel: lost the connection to rank 0")),
        };
        let mut d = Dec(&body);
        let r: Result<()> = match cmd {
            CMD_FORWARD => decode_batch(&mut d).and_then(|b| backend.forward_pass(&b).map(|_| ())),
            CMD_BEGIN => (|| {
                let seq = d.u64()?;
                let cached = d.u64()? as usize;
                backend.begin_sequence(seq, cached)
            })(),
            CMD_CLEAR => d.u64().map(|s| backend.clear_sequence(s)),
            CMD_RELEASE => d.u32s().map(|b| backend.release_blocks(&b)),
            CMD_RELEASE_CACHED => {
                backend.release_cached_memory();
                Ok(())
            }
            CMD_LOAD_ADAPTER => (|| {
                let id = d.u32()?;
                let path = String::from_utf8(d.bytes()?)?;
                backend.load_adapter(id, Path::new(&path))
            })(),
            CMD_UNLOAD_ADAPTER => d.u32().map(|id| backend.unload_adapter(id)),
            CMD_SHUTDOWN => return Ok(()),
            c => Err(anyhow!("tensor parallel: unknown command {c}")),
        };
        if let Err(e) = &r {
            tracing::error!("tensor parallel worker: {e:#}");
        }
        send_status(&mut control, &r)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_roundtrips_through_the_wire_format() -> Result<()> {
        let b = BatchInput {
            seq_ids: vec![7, 9],
            token_ids: vec![1, 2, 3, 4],
            cu_seqlens: vec![0, 3, 4],
            block_tables: vec![vec![0, 5], vec![2]],
            is_prefill: vec![true, false],
            media: vec![
                Arc::new(MediaInputs { images: vec![MediaSource::Bytes(vec![1u8, 2, 3].into())], audio: vec![] }),
                Arc::new(MediaInputs::default()),
            ],
            need_logits: vec![false, true],
            sampling: vec![None, Some(SampleParams { temperature: 0.7, top_p: 0.9, top_k: 40, repetition_penalty: 1.1, max_new_tokens: 5, ignore_eos: false })],
            penalty_tokens: vec![vec![], vec![4, 4]],
            adapters: vec![AdapterMix::new([(3, 0.7), (1, -0.2)])?, AdapterMix::default()],
        };
        let mut e = Enc::default();
        encode_batch(&mut e, &b);
        let got = decode_batch(&mut Dec(&e.0))?;
        assert_eq!(format!("{got:?}"), format!("{b:?}"));
        Ok(())
    }
}
