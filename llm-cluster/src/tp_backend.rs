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
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError};

use crate::collective::{TcpGroup, IO_TIMEOUT, OTHER_RANK_FAILED};

const CMD_FORWARD: u8 = 1;
const CMD_BEGIN: u8 = 2;
const CMD_CLEAR: u8 = 3;
const CMD_RELEASE: u8 = 4;
const CMD_RELEASE_CACHED: u8 = 5;
const CMD_SHUTDOWN: u8 = 6;
const CMD_LOAD_ADAPTER: u8 = 7;
const CMD_UNLOAD_ADAPTER: u8 = 8;
const CMD_SETTLE: u8 = 9;
const CMD_REWIND: u8 = 10;
const READY: u8 = 0xAA;
/// Longest control message: a batch with the images of its requests.
const MAX_MESSAGE: usize = 1 << 30;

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
    e.len(b.guesses.len());
    b.guesses.iter().for_each(|&g| e.u64(g as u64));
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
    let n = d.len()?;
    let guesses = (0..n).map(|_| Ok(d.u64()? as usize)).collect::<Result<Vec<_>>>()?;
    Ok(BatchInput {
        guesses,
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
    if n > MAX_MESSAGE {
        bail!("tensor parallel: control message of {n} bytes refused");
    }
    // Grows with what arrives, not with what the header promises.
    let mut buf = Vec::new();
    if s.take(n as u64).read_to_end(&mut buf)? < n {
        bail!("tensor parallel: a control message was cut short");
    }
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

/// The rank's own error, if it had one; the outer error is the connection's.
fn recv_status(s: &mut TcpStream, rank: usize) -> Result<Option<String>> {
    let (_, body) = recv_msg(s).with_context(|| format!("tensor parallel: rank {rank} stopped responding"))?;
    Ok((!body.is_empty()).then(|| String::from_utf8_lossy(&body).into_owned()))
}

/// What must be the same on every rank for them to run one model together.
/// Weights are stored as each device needs it and are not compared.
fn fingerprint(backend: &dyn LlmBackend, meta: &ModelMeta) -> String {
    format!(
        "{}, {} layers x {}, vocabulary {}, context {} {}, images {}, audio {}, {:?}",
        meta.arch,
        meta.n_layers,
        meta.hidden_dim,
        meta.vocab_size,
        meta.max_seq_len,
        // `--context`: how much KV cache a rank makes room for.
        std::env::var("LLM_KV_TARGET_TOKENS").unwrap_or_default(),
        meta.has_vision_encoder,
        meta.has_audio_encoder,
        backend.kv_cache_config()
    )
}

/// Rank 0's view of the group: an `LlmBackend` that keeps the other ranks in
/// lockstep with every call the scheduler makes.
pub struct TpLeader {
    inner: Box<dyn LlmBackend>,
    group: Arc<TcpGroup>,
    workers: Mutex<Vec<TcpStream>>,
    /// Why the group ended, once it did.
    broken: OnceLock<String>,
    name: String,
}

impl TpLeader {
    /// Wraps the loaded rank-0 backend; waits until every worker reports its
    /// model loaded (or fails with that worker's load error).
    pub fn new(inner: Box<dyn LlmBackend>, meta: &ModelMeta, group: Arc<TcpGroup>, mut workers: Vec<TcpStream>) -> Result<Self> {
        let ours = fingerprint(inner.as_ref(), meta);
        for (i, w) in workers.iter_mut().enumerate() {
            let (tag, body) = recv_msg(w).with_context(|| format!("tensor parallel: rank {} never became ready", i + 1))?;
            let body = String::from_utf8_lossy(&body);
            if tag != READY {
                bail!("tensor parallel: rank {} failed to load: {body}", i + 1);
            }
            if body != ours {
                bail!("tensor parallel: rank {} loaded something else than rank 0 ({body}; here {ours}); start all ranks with the same model and options", i + 1);
            }
            w.set_read_timeout(Some(IO_TIMEOUT))?;
        }
        group.loaded()?;
        let name = format!("{} (tensor parallel x{})", inner.name(), workers.len() + 1);
        Ok(Self { inner, group, workers: Mutex::new(workers), broken: OnceLock::new(), name })
    }

    /// Sends `cmd` to every worker, runs `local`, then collects the workers'
    /// statuses. If a rank fails, all of them stop and report it, and the
    /// group goes on: like a single backend, it holds no state of the failed
    /// call that the scheduler does not clear. A lost connection ends it.
    fn mirrored<T>(&self, cmd: u8, payload: &[u8], local: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(why) = self.broken.get() {
            bail!("tensor parallel: the group ended ({why}); restart all ranks");
        }
        if payload.len() > MAX_MESSAGE {
            bail!("tensor parallel: a step of {} bytes is too large to send to the other ranks", payload.len());
        }
        let mut ws = self.workers.lock().map_err(|_| anyhow!("tensor parallel: worker lock poisoned"))?;
        self.run(&mut ws, cmd, payload, local).unwrap_or_else(|e| {
            self.end(&ws, format!("{e:#}"));
            Err(e)
        })
    }

    /// The outer error is a connection's, the inner one a rank's.
    fn run<T>(&self, ws: &mut [TcpStream], cmd: u8, payload: &[u8], local: impl FnOnce() -> Result<T>) -> Result<Result<T>> {
        for (i, w) in ws.iter_mut().enumerate() {
            send_msg(w, cmd, payload).with_context(|| format!("tensor parallel: rank {} is gone", i + 1))?;
        }
        let out = local();
        // Before the statuses: a worker may still be sending to this rank.
        if let Err(e) = &out {
            self.settle(ws).with_context(|| format!("{e:#}"))?;
        }
        let mut errors = Vec::new();
        for (i, w) in ws.iter_mut().enumerate() {
            errors.extend(recv_status(w, i + 1)?.map(|e| (i + 1, e)));
        }
        match &out {
            Ok(_) if errors.is_empty() => return Ok(out),
            Ok(_) => self.settle(ws)?,
            Err(e) => errors.insert(0, (0, format!("{e:#}"))),
        }
        for (i, w) in ws.iter_mut().enumerate() {
            if let Some(e) = recv_status(w, i + 1)? {
                bail!("tensor parallel: rank {} could not recover: {e}", i + 1);
            }
        }
        // The cause, not the ranks that stopped because of it; once, if it is
        // the same everywhere.
        if errors.iter().any(|(_, e)| !e.contains(OTHER_RANK_FAILED)) {
            errors.retain(|(_, e)| !e.contains(OTHER_RANK_FAILED));
        }
        errors.dedup_by(|b, a| a.1 == b.1);
        let errors: Vec<String> = errors.into_iter().map(|(rank, e)| format!("rank {rank}: {e}")).collect();
        Ok(Err(anyhow!("tensor parallel: {}", errors.join("; "))))
    }

    /// Has every rank empty its part of the ring; each answers with a status.
    fn settle(&self, ws: &mut [TcpStream]) -> Result<()> {
        for w in ws.iter_mut() {
            send_msg(w, CMD_SETTLE, &[])?;
        }
        self.group.settle()
    }

    /// Ends the group; the closed connections tell the workers.
    fn end(&self, ws: &[TcpStream], why: String) {
        tracing::error!("tensor parallel: the group ended: {why}");
        let _ = self.broken.set(why);
        self.group.close();
        for w in ws {
            let _ = w.shutdown(std::net::Shutdown::Both);
        }
    }

    /// Whether a worker closed its connection while nothing was asked of it.
    fn lost_worker(ws: &MutexGuard<'_, Vec<TcpStream>>) -> Option<String> {
        ws.iter().enumerate().find_map(|(i, w)| {
            w.set_nonblocking(true).ok()?;
            let seen = w.peek(&mut [0u8]);
            w.set_nonblocking(false).ok()?;
            match seen {
                Ok(0) => Some(format!("rank {} is gone", i + 1)),
                Err(e) if e.kind() != std::io::ErrorKind::WouldBlock => Some(format!("rank {} is gone: {e}", i + 1)),
                _ => None,
            }
        })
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

    fn supports_rewind(&self) -> bool {
        self.inner.supports_rewind()
    }

    fn rewind(&self, seq_id: SeqId, tokens: usize) -> Result<()> {
        let mut e = Enc::default();
        e.u64(seq_id);
        e.u64(tokens as u64);
        self.mirrored(CMD_REWIND, &e.0, || self.inner.rewind(seq_id, tokens))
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

    fn device_memory(&self) -> Option<(u64, u64)> {
        self.inner.device_memory()
    }

    fn failure(&self) -> Option<String> {
        if self.broken.get().is_none() {
            match self.workers.try_lock() {
                Ok(ws) => {
                    if let Some(why) = Self::lost_worker(&ws) {
                        self.end(&ws, why);
                    }
                }
                Err(TryLockError::Poisoned(_)) => return Some("a step of rank 0 panicked".to_string()),
                Err(TryLockError::WouldBlock) => {} // at work
            }
        }
        self.broken.get().cloned()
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
        let loaded = self.mirrored(CMD_LOAD_ADAPTER, &e.0, || self.inner.load_adapter(id, path));
        if loaded.is_err() && self.broken.get().is_none() {
            // Some ranks may have it.
            self.unload_adapter(id);
        }
        loaded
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
pub fn run_worker(loaded: Result<(Box<dyn LlmBackend>, ModelMeta)>, group: Arc<TcpGroup>, mut control: TcpStream) -> Result<()> {
    // An idle server sends nothing for arbitrarily long.
    control.set_read_timeout(None)?;
    let backend = match loaded {
        Ok((b, meta)) => {
            group.loaded()?;
            send_msg(&mut control, READY, fingerprint(b.as_ref(), &meta).as_bytes())?;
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
            CMD_REWIND => (|| {
                let seq = d.u64()?;
                let tokens = d.u64()? as usize;
                backend.rewind(seq, tokens)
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
            CMD_SETTLE => {
                group.settle()?;
                Ok(())
            }
            CMD_SHUTDOWN => return Ok(()),
            c => Err(anyhow!("tensor parallel: unknown command {c}")),
        };
        if let Err(e) = &r {
            tracing::error!("tensor parallel worker: {e:#}");
            // So that no other rank waits for this one in a reduction.
            group.leave()?;
        }
        send_status(&mut control, &r)?;
        if r.is_err() {
            group.drain()?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collective::{tests::free_ports, Control};
    use llm_core::backend::DummyBackend;
    use llm_core::tp::Collective;
    use std::time::{Duration, Instant};

    /// Sums three large buffers per step, and fails where the step says so:
    /// tokens = [rank, before which reduction].
    struct Reducing {
        group: Arc<TcpGroup>,
        block_size: usize,
    }

    impl Reducing {
        fn step(&self, rank: usize, at: usize) -> Result<Vec<f32>> {
            let mut out = Vec::new();
            for i in 0..4 {
                if rank == self.group.rank() && at == i {
                    bail!("rank {rank} is out of memory");
                }
                if i < 3 {
                    // More than the socket buffers hold.
                    let mut v = vec![1f32; 3_000_000];
                    self.group.all_reduce_sum(&mut v)?;
                    out.push(v[v.len() - 1]);
                }
            }
            Ok(out)
        }
    }

    impl LlmBackend for Reducing {
        fn load_weights(&mut self, _: &Path) -> Result<ModelMeta> {
            Ok(DummyBackend::new().meta)
        }
        fn forward_pass(&self, b: &BatchInput) -> Result<BatchOutput> {
            let sums = self.step(b.token_ids[0] as usize, b.token_ids[1] as usize)?;
            Ok(BatchOutput { seq_ids: vec![1], next_tokens: vec![0], logits: Some(vec![sums]) })
        }
        fn sample(&self, _: &[f32], _: &SampleParams, _: &[TokenId]) -> Result<TokenId> {
            Ok(0)
        }
        fn kv_cache_config(&self) -> KvCacheConfig {
            KvCacheConfig { block_size: self.block_size, ..DummyBackend::new().kv_cache_config() }
        }
        fn name(&self) -> &str {
            "reducing"
        }
        fn load_adapter(&self, id: llm_core::adapter::AdapterId, _: &Path) -> Result<()> {
            self.step(id as usize, 1).map(|_| ())
        }
    }

    type Worker = std::thread::JoinHandle<Result<()>>;

    /// The leader and workers of a group on this machine; `block_size` is each
    /// rank's.
    fn group(world: usize, block_size: fn(usize) -> usize) -> Result<(Result<TpLeader>, Vec<Worker>)> {
        let peers = free_ports(world)?;
        let join = move |rank: usize, peers: &[std::net::SocketAddr]| -> Result<(Box<Reducing>, Arc<TcpGroup>, Control)> {
            let (group, control) = TcpGroup::connect(rank, peers, "key")?;
            Ok((Box::new(Reducing { group: group.clone(), block_size: block_size(rank) }), group, control))
        };
        let workers = (1..world)
            .map(|rank| {
                let peers = peers.clone();
                std::thread::spawn(move || {
                    let (backend, group, control) = join(rank, &peers)?;
                    let Control::Worker(control) = control else { bail!("rank {rank} is no worker") };
                    run_worker(Ok((backend, DummyBackend::new().meta)), group, control)
                })
            })
            .collect();
        let (backend, group, control) = join(0, &peers)?;
        let Control::Leader(controls) = control else { bail!("rank 0 does not lead") };
        Ok((TpLeader::new(backend, &DummyBackend::new().meta, group, controls), workers))
    }

    fn batch(rank: usize, at: usize) -> BatchInput {
        BatchInput {
            seq_ids: vec![1],
            token_ids: vec![rank as u32, at as u32],
            cu_seqlens: vec![0, 2],
            block_tables: vec![vec![0]],
            is_prefill: vec![true],
            media: vec![],
            need_logits: vec![true],
            sampling: vec![],
            penalty_tokens: vec![],
            adapters: vec![],
            guesses: vec![],
        }
    }

    fn finish(leader: TpLeader, workers: Vec<Worker>) -> Result<()> {
        drop(leader);
        for w in workers {
            w.join().map_err(|_| anyhow!("worker panicked"))??;
        }
        Ok(())
    }

    #[test]
    fn a_failing_rank_fails_the_step_everywhere_and_the_group_goes_on() -> Result<()> {
        for world in [2usize, 3] {
            let (leader, workers) = group(world, |_| 16)?;
            let leader = leader?;
            let works = || -> Result<()> {
                let out = leader.forward_pass(&batch(99, 0))?;
                assert_eq!(out.logits, Some(vec![vec![world as f32; 3]]));
                Ok(())
            };
            works()?;
            for rank in 0..world {
                for at in 0..4 {
                    let t = Instant::now();
                    let e = leader.forward_pass(&batch(rank, at)).err().ok_or_else(|| anyhow!("no error"))?;
                    assert!(format!("{e:#}").contains(&format!("rank {rank} is out of memory")), "world {world}: {e:#}");
                    assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
                    assert_eq!(leader.failure(), None);
                    works()?;
                }
                assert!(leader.load_adapter(rank as u32, Path::new("bad")).is_err());
                works()?;
            }
            finish(leader, workers)?;
        }
        Ok(())
    }

    #[test]
    fn a_lost_rank_is_reported_and_ends_the_other_workers() -> Result<()> {
        let peers = free_ports(3)?;
        let spawn = |rank: usize, stays: bool| -> Worker {
            let peers = peers.clone();
            std::thread::spawn(move || {
                let (group, control) = TcpGroup::connect(rank, &peers, "")?;
                let Control::Worker(mut control) = control else { bail!("rank {rank} is no worker") };
                let backend = Box::new(Reducing { group: group.clone(), block_size: 16 });
                let meta = DummyBackend::new().meta;
                if stays {
                    return run_worker(Ok((backend, meta)), group, control);
                }
                send_msg(&mut control, READY, fingerprint(backend.as_ref(), &meta).as_bytes())
            })
        };
        let (leaves, stays) = (spawn(1, false), spawn(2, true));
        let (group, control) = TcpGroup::connect(0, &peers, "")?;
        let Control::Leader(controls) = control else { bail!("rank 0 does not lead") };
        let backend = Box::new(Reducing { group: group.clone(), block_size: 16 });
        let leader = TpLeader::new(backend, &DummyBackend::new().meta, group, controls)?;
        leaves.join().map_err(|_| anyhow!("worker panicked"))??;
        // The socket closes a moment after the thread ends at the latest.
        let t = Instant::now();
        while leader.failure().is_none() && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(leader.failure().is_some_and(|why| why.contains("rank 1 is gone")), "{:?}", leader.failure());
        assert!(leader.forward_pass(&batch(99, 0)).is_err());
        assert!(stays.join().map_err(|_| anyhow!("worker panicked"))?.is_err(), "rank 2 still runs");
        Ok(())
    }

    #[test]
    fn a_rank_lost_during_a_step_ends_it() -> Result<()> {
        let peers = free_ports(2)?;
        let theirs = peers.clone();
        let worker = std::thread::spawn(move || -> Result<()> {
            let (group, control) = TcpGroup::connect(1, &theirs, "")?;
            let Control::Worker(mut control) = control else { bail!("no worker") };
            let backend = Reducing { group: group.clone(), block_size: 16 };
            send_msg(&mut control, READY, fingerprint(&backend, &DummyBackend::new().meta).as_bytes())?;
            recv_msg(&mut control)?;
            group.all_reduce_sum(&mut vec![1f32; 3_000_000]) // then the process dies
        });
        let (group, control) = TcpGroup::connect(0, &peers, "")?;
        let Control::Leader(controls) = control else { bail!("rank 0 does not lead") };
        let backend = Box::new(Reducing { group: group.clone(), block_size: 16 });
        let leader = TpLeader::new(backend, &DummyBackend::new().meta, group, controls)?;
        let t = Instant::now();
        assert!(leader.forward_pass(&batch(99, 0)).is_err());
        assert!(leader.failure().is_some());
        assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
        worker.join().map_err(|_| anyhow!("worker panicked"))?
    }

    /// E.g. a GPU rank with 32-token pages beside a CPU rank with 16-token blocks.
    #[test]
    fn ranks_that_store_kv_differently_are_refused() -> Result<()> {
        let (leader, workers) = group(2, |rank| 16 << rank)?;
        let e = leader.err().ok_or_else(|| anyhow!("accepted"))?;
        assert!(format!("{e:#}").contains("same model and options"), "{e:#}");
        for w in workers {
            assert!(w.join().map_err(|_| anyhow!("worker panicked"))?.is_err());
        }
        Ok(())
    }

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
            guesses: vec![2, 0],
        };
        let mut e = Enc::default();
        encode_batch(&mut e, &b);
        let got = decode_batch(&mut Dec(&e.0))?;
        assert_eq!(format!("{got:?}"), format!("{b:?}"));
        Ok(())
    }
}
