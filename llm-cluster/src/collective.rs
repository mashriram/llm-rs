//! TCP process group for tensor parallelism.
//!
//! Every rank listens on its own address. The ranks form a ring (each one
//! connected to the next) for the all-reduce, and rank 0 additionally holds
//! a control connection to every other rank (see `tp_backend`). Connections
//! are made once and reused for every reduction.
//!
//! The all-reduce is a ring reduce-scatter + all-gather: every element is
//! summed in one fixed rank order and then copied, so all ranks end up with
//! bit-identical results.
//!
//! Every message on the ring starts with its length. A rank that fails between
//! two reductions sends [`END`] instead of data ([`TcpGroup::leave`]): the next
//! rank stops its reduction, sends `END` in turn, and so on around the ring, so
//! nobody waits for data that will not come. Reading up to the previous rank's
//! `END` ([`TcpGroup::drain`]) then leaves every connection empty and the group
//! can go on. Only a transport error breaks it for good.
//!
//! The connections are not encrypted. With a key (`LLM_TP_KEY`) both ends of a
//! connection prove that they know it before anything else is accepted.

use anyhow::{anyhow, bail, Context, Result};
use llm_core::tp::Collective;
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long a rank waits for its peers to come up.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(300);
/// Longest a rank waits on a peer during a reduction or a command: one
/// layer of the slowest rank, or a whole forward pass for control replies.
pub const IO_TIMEOUT: Duration = Duration::from_secs(600);
/// The same while models load: one rank may read from a slow disk what
/// another has in its cache.
pub const LOAD_TIMEOUT: Duration = Duration::from_secs(3600);
/// How long a connected peer may take for its part of the handshake.
const HELLO_TIMEOUT: Duration = Duration::from_secs(5);

const TAG_RING: u8 = b'R';
const TAG_CONTROL: u8 = b'C';
/// Ends with the version of the protocol, control messages included.
const MAGIC: &[u8; 4] = b"LLT2";
/// Magic, tag, rank, world size, nonce.
const HELLO: usize = 29;
/// Nonce, world size, proof.
const ANSWER: usize = 52;
/// The error of a rank that only stopped because of another one's.
pub(crate) const OTHER_RANK_FAILED: &str = "another rank failed";
/// In place of a length: this rank reduces nothing more in this step.
const END: u32 = u32::MAX;

/// Element range of chunk `idx` when `len` elements are split in `n`.
fn chunk_bounds(len: usize, n: usize, idx: usize) -> (usize, usize) {
    let base = len / n;
    let rem = len % n;
    let start = idx * base + idx.min(rem);
    (start, start + base + usize::from(idx < rem))
}

pub struct TcpGroup {
    rank: usize,
    world: usize,
    ring: Mutex<Option<Ring>>,
    broken: AtomicBool,
}

struct Ring {
    next: TcpStream,
    prev: TcpStream,
    /// `END` was sent to the next rank / read from the previous one.
    left: bool,
    prev_left: bool,
}

/// What arrived from the previous rank.
enum Got {
    Data,
    End,
    /// Data of another length than this rank reduces.
    Other(usize),
}

/// The control side of a group: rank 0 talks to every other rank.
pub enum Control {
    Leader(Vec<TcpStream>),
    Worker(TcpStream),
    Single,
}

fn configure(s: &TcpStream) -> Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(LOAD_TIMEOUT))?;
    s.set_write_timeout(Some(IO_TIMEOUT))?;
    // Notices a machine that is gone, also where no timeout applies.
    let probe = socket2::TcpKeepalive::new().with_time(Duration::from_secs(60)).with_interval(Duration::from_secs(10));
    socket2::SockRef::from(s).set_tcp_keepalive(&probe)?;
    Ok(())
}

fn hello(tag: u8, rank: usize, world: usize) -> [u8; HELLO] {
    let mut b = [0u8; HELLO];
    b[..4].copy_from_slice(MAGIC);
    b[4] = tag;
    b[5..9].copy_from_slice(&(rank as u32).to_le_bytes());
    b[9..13].copy_from_slice(&(world as u32).to_le_bytes());
    b[13..].copy_from_slice(&rand::random::<[u8; 16]>());
    b
}

/// Proof of knowing `key`, for one handshake and one direction of it.
fn proof(key: &str, from: u8, hello: &[u8], nonce: &[u8]) -> [u8; 32] {
    let k = Sha256::digest(key.as_bytes());
    let inner = Sha256::new().chain_update(k).chain_update([from]).chain_update(hello).chain_update(nonce).finalize();
    Sha256::new().chain_update(k).chain_update(inner).finalize().into()
}

/// Compares without telling by its duration how much was right.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

/// Connects to the rank at `addr`, again and again until it is up.
fn dial(addr: SocketAddr, hello: &[u8; HELLO], key: &str, deadline: Instant) -> Result<TcpStream> {
    let attempt = || -> io::Result<(TcpStream, [u8; ANSWER])> {
        let mut s = TcpStream::connect(addr)?;
        s.set_read_timeout(Some(6 * HELLO_TIMEOUT))?;
        s.write_all(hello)?;
        let mut answer = [0u8; ANSWER];
        s.read_exact(&mut answer)?;
        Ok((s, answer))
    };
    loop {
        match attempt() {
            Ok((mut s, answer)) => {
                let (nonce, theirs) = answer.split_at(20);
                if !same(theirs, &proof(key, b'A', hello, nonce)) {
                    bail!("tensor parallel: the rank at {addr} has another LLM_TP_KEY");
                }
                s.write_all(&proof(key, b'D', hello, nonce))?;
                let (ours, world) = (number(hello, 9), number(nonce, 16));
                if world != ours {
                    bail!("tensor parallel: the rank at {addr} was started with world size {world}, this rank with {ours}");
                }
                return Ok(s);
            }
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(anyhow::Error::new(e).context(format!("tensor parallel: cannot reach rank at {addr}"))),
        }
    }
}

fn number(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

/// The other end of [`dial`]: the tag, rank and world size of a peer that
/// proved to know `key`.
fn welcome(s: &mut TcpStream, key: &str, world: usize) -> Result<(u8, usize, usize)> {
    s.set_nonblocking(false)?;
    s.set_read_timeout(Some(HELLO_TIMEOUT))?;
    s.set_write_timeout(Some(HELLO_TIMEOUT))?;
    let mut h = [0u8; HELLO];
    s.read_exact(&mut h[..4])?;
    if h[..3] != MAGIC[..3] {
        bail!("it is not a rank");
    }
    if h[3] != MAGIC[3] {
        bail!("it runs another version of llm-rs");
    }
    s.read_exact(&mut h[4..])?;
    let mut nonce = [0u8; 20];
    nonce[..16].copy_from_slice(&rand::random::<[u8; 16]>());
    nonce[16..].copy_from_slice(&(world as u32).to_le_bytes());
    s.write_all(&[&nonce[..], &proof(key, b'A', &h, &nonce)].concat())?;
    let mut theirs = [0u8; 32];
    s.read_exact(&mut theirs)?;
    if !same(&theirs, &proof(key, b'D', &h, &nonce)) {
        bail!("it has another LLM_TP_KEY");
    }
    Ok((h[4], number(&h, 5), number(&h, 9)))
}

impl TcpGroup {
    /// Joins the group as `rank`; blocks until every connection is up. Every
    /// rank must have the same `key` (empty: none).
    pub fn connect(rank: usize, peers: &[SocketAddr], key: &str) -> Result<(std::sync::Arc<Self>, Control)> {
        let world = peers.len();
        if rank >= world {
            bail!("tensor parallel: rank {rank} out of range for {world} peers");
        }
        if world == 1 {
            let g = Self { rank, world, ring: Mutex::new(None), broken: AtomicBool::new(false) };
            return Ok((std::sync::Arc::new(g), Control::Single));
        }
        let listener = TcpListener::bind(peers[rank])
            .with_context(|| format!("tensor parallel: rank {rank} cannot listen on {}", peers[rank]))?;
        let deadline = Instant::now() + CONNECT_TIMEOUT;
        let next_addr = peers[(rank + 1) % world];
        let workers: Vec<SocketAddr> = if rank == 0 { peers[1..].to_vec() } else { vec![] };

        let secret = key.to_string();
        type Dialed = Result<(TcpStream, Vec<TcpStream>)>;
        let join = |d: std::thread::JoinHandle<Dialed>| -> Dialed {
            d.join().map_err(|_| anyhow!("tensor parallel: connect thread panicked"))?
        };
        let mut dialed = None;
        let mut dialer = Some(std::thread::spawn(move || -> Dialed {
            let next = dial(next_addr, &hello(TAG_RING, rank, world), &secret, deadline)?;
            let ctl = workers.into_iter().map(|a| dial(a, &hello(TAG_CONTROL, rank, world), &secret, deadline));
            Ok((next, ctl.collect::<Result<_>>()?))
        }));

        let prev_rank = (rank + world - 1) % world;
        let mut prev: Option<TcpStream> = None;
        let mut control: Option<TcpStream> = None;
        let want_control = rank != 0;
        listener.set_nonblocking(true)?;
        while prev.is_none() || (want_control && control.is_none()) {
            if Instant::now() > deadline {
                bail!("tensor parallel: rank {rank} timed out waiting for its peers to connect");
            }
            // An error there, such as a wrong key, is final: do not wait it out.
            if let Some(d) = dialer.take_if(|d| d.is_finished()) {
                dialed = Some(join(d)?);
            }
            let (mut s, from) = match listener.accept() {
                Ok(c) => c,
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
            };
            // Anyone can connect: a port scan or a health check must not end
            // the group before it starts.
            let (tag, from, w) = match welcome(&mut s, key, world) {
                Ok(peer) => peer,
                Err(e) => {
                    tracing::warn!("tensor parallel: refused a connection from {from}: {e:#}");
                    continue;
                }
            };
            if w != world {
                bail!("tensor parallel: rank {from} was started with world size {w}, this rank with {world}");
            }
            match tag {
                TAG_RING if from == prev_rank => prev = Some(s),
                TAG_CONTROL if from == 0 && want_control => control = Some(s),
                t => bail!("tensor parallel: unexpected connection (tag {t}) from rank {from}"),
            }
        }
        let (next, ctl) = match (dialed, dialer) {
            (Some(d), _) => d,
            (None, Some(d)) => join(d)?,
            (None, None) => bail!("tensor parallel: no connection to the next rank"),
        };
        let prev = prev.ok_or_else(|| anyhow!("tensor parallel: no ring connection"))?;
        for s in [&next, &prev].into_iter().chain(ctl.iter()).chain(control.iter()) {
            configure(s)?;
        }
        let control = match (rank, control) {
            (0, _) => Control::Leader(ctl),
            (_, Some(c)) => Control::Worker(c),
            (_, None) => bail!("tensor parallel: no control connection"),
        };
        let ring = Ring { next, prev, left: false, prev_left: false };
        let g = Self { rank, world, ring: Mutex::new(Some(ring)), broken: AtomicBool::new(false) };
        Ok((std::sync::Arc::new(g), control))
    }

    fn with_ring<T>(&self, f: impl FnOnce(&mut Ring) -> Result<T>) -> Result<T> {
        let mut guard = self.ring.lock().map_err(|_| anyhow!("tensor parallel: ring lock poisoned"))?;
        f(guard.as_mut().ok_or_else(|| anyhow!("tensor parallel: no ring"))?)
    }

    /// All ranks have loaded: from now on nobody takes long to answer.
    pub fn loaded(&self) -> Result<()> {
        self.with_ring(|ring| Ok(ring.prev.set_read_timeout(Some(IO_TIMEOUT))?))
    }

    /// Tells the next rank that this one failed and reduces nothing more.
    pub fn leave(&self) -> Result<()> {
        self.with_ring(|ring| Ok(ring.leave()?))
    }

    /// Reads and drops what the previous rank still sent, up to its `END`.
    pub fn drain(&self) -> Result<()> {
        self.with_ring(|ring| {
            while !ring.prev_left {
                match recv_length(&mut ring.prev)? {
                    END => ring.prev_left = true,
                    n => skip(&mut ring.prev, n)?,
                }
            }
            Ok(())
        })
    }

    /// Empties the ring after a rank failed, so that it can be used again.
    /// Every rank has to take part.
    pub fn settle(&self) -> Result<()> {
        self.leave()?;
        self.drain()?;
        self.with_ring(|ring| {
            (ring.left, ring.prev_left) = (false, false);
            Ok(())
        })
    }

    /// Ends the group: every rank that still waits for this one gets an error.
    pub fn close(&self) {
        self.broken.store(true, Ordering::Release);
        let _ = self.with_ring(|ring| {
            ring.shut();
            Ok(())
        });
    }
}

impl Ring {
    fn leave(&mut self) -> io::Result<()> {
        if !self.left {
            self.next.write_all(&END.to_le_bytes())?;
            self.left = true;
        }
        Ok(())
    }

    fn shut(&self) {
        for s in [&self.next, &self.prev] {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }

    /// Sums `buf` over `n` ranks. The outer error is the transport's; the
    /// inner one leaves the ring usable once it is settled.
    fn reduce(&mut self, buf: &mut [f32], r: usize, n: usize) -> io::Result<Result<()>> {
        if self.left {
            return Ok(Err(anyhow!("this rank has already failed in this step")));
        }
        let mut send = Vec::new();
        let mut recv = Vec::new();
        // Reduce-scatter: after n-1 steps rank r owns the full sum of chunk (r+1)%n.
        // All-gather: pass the finished chunks around the ring.
        for phase in 0..2 {
            for step in 0..n - 1 {
                let send_idx = (r + n - step + phase) % n;
                let recv_idx = (r + n - step - 1 + phase) % n;
                let (s0, s1) = chunk_bounds(buf.len(), n, send_idx);
                let (r0, r1) = chunk_bounds(buf.len(), n, recv_idx);
                send.clear();
                send.extend_from_slice(&(((s1 - s0) * 4) as u32).to_le_bytes());
                for v in &buf[s0..s1] {
                    send.extend_from_slice(&v.to_le_bytes());
                }
                recv.resize((r1 - r0) * 4, 0);
                let why = match exchange(&mut self.next, &mut self.prev, &send, &mut recv)? {
                    Got::Data => None,
                    Got::End => {
                        self.prev_left = true;
                        Some(anyhow!(OTHER_RANK_FAILED))
                    }
                    Got::Other(len) => Some(anyhow!("the ranks are not at the same operation: {len} bytes came, not {}", recv.len())),
                };
                if let Some(why) = why {
                    self.leave()?;
                    return Ok(Err(why));
                }
                for (dst, b) in buf[r0..r1].iter_mut().zip(recv.chunks_exact(4)) {
                    let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    if phase == 0 {
                        *dst += v;
                    } else {
                        *dst = v;
                    }
                }
            }
        }
        Ok(Ok(()))
    }
}

fn recv_length(prev: &mut TcpStream) -> io::Result<u32> {
    let mut b = [0u8; 4];
    prev.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn skip(prev: &mut TcpStream, n: u32) -> io::Result<()> {
    match io::copy(&mut prev.take(n as u64), &mut io::sink())? {
        got if got == n as u64 => Ok(()),
        _ => Err(io::ErrorKind::UnexpectedEof.into()),
    }
}

/// Send to the next rank while receiving from the previous one. Small
/// messages fit in the socket buffers; large ones send on a helper thread
/// so two ranks writing to each other cannot deadlock.
fn exchange(next: &mut TcpStream, prev: &mut TcpStream, send: &[u8], recv: &mut [u8]) -> io::Result<Got> {
    let mut receive = || match recv_length(prev)? {
        END => Ok(Got::End),
        n if n as usize == recv.len() => prev.read_exact(recv).map(|_| Got::Data),
        n => skip(prev, n).map(|_| Got::Other(n as usize)),
    };
    if send.len() <= 32 * 1024 {
        next.write_all(send)?;
        return receive();
    }
    std::thread::scope(|sc| {
        let h = sc.spawn(|| next.write_all(send));
        let got = receive();
        h.join().map_err(|_| io::Error::other("send thread panicked"))??;
        got
    })
}

impl Collective for TcpGroup {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world_size(&self) -> usize {
        self.world
    }
    fn all_reduce_sum(&self, buf: &mut [f32]) -> Result<()> {
        if self.world == 1 {
            return Ok(());
        }
        if self.broken.load(Ordering::Acquire) {
            bail!("tensor parallel: process group is broken by an earlier failure; restart all ranks");
        }
        // Above it a chunk's length would not fit the message header.
        if buf.len() > (1 << 29) {
            bail!("tensor parallel: cannot reduce {} values at once", buf.len());
        }
        self.with_ring(|ring| match ring.reduce(buf, self.rank, self.world) {
            Ok(done) => done,
            Err(e) => {
                // Pass it on: the neighbours wait on connections that are up.
                ring.shut();
                self.broken.store(true, Ordering::Release);
                Err(e.into())
            }
        })
        .context("tensor parallel: all-reduce failed")
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn free_ports(n: usize) -> Result<Vec<SocketAddr>> {
        let ls: Vec<TcpListener> = (0..n).map(|_| TcpListener::bind("127.0.0.1:0")).collect::<std::io::Result<_>>()?;
        Ok(ls.iter().map(|l| l.local_addr()).collect::<std::io::Result<_>>()?)
    }

    #[test]
    fn chunk_bounds_cover_everything() {
        for len in 0..20 {
            for n in 1..5 {
                let mut next = 0;
                for i in 0..n {
                    let (a, b) = chunk_bounds(len, n, i);
                    assert_eq!(a, next);
                    next = b;
                }
                assert_eq!(next, len);
            }
        }
    }

    /// What each rank of a group gets from [`TcpGroup::connect`].
    fn connect_all(ranks: Vec<(usize, Vec<SocketAddr>, &'static str)>) -> Vec<Option<String>> {
        let hs: Vec<_> = ranks
            .into_iter()
            .map(|(rank, peers, key)| std::thread::spawn(move || TcpGroup::connect(rank, &peers, key).err().map(|e| format!("{e:#}"))))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Some("panicked".to_string()))).collect()
    }

    #[test]
    fn strangers_do_not_stop_a_group_from_starting() -> Result<()> {
        let peers = free_ports(2)?;
        let theirs = peers.clone();
        let rank0 = std::thread::spawn(move || TcpGroup::connect(0, &theirs, "secret").map(|_| ()));
        let mut stranger = loop {
            match TcpStream::connect(peers[0]) {
                Ok(s) => break s,
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        stranger.write_all(b"GET /health HTTP/1.1\r\n\r\n")?;
        drop(TcpStream::connect(peers[0])?);
        // Knows the protocol but not the key.
        let mut thief = TcpStream::connect(peers[0])?;
        thief.write_all(&hello(TAG_RING, 1, 2))?;
        let mut answer = [0u8; ANSWER];
        thief.read_exact(&mut answer)?;
        thief.write_all(&[0; 32])?;
        TcpGroup::connect(1, &peers, "secret")?;
        rank0.join().map_err(|_| anyhow!("rank panicked"))?
    }

    #[test]
    fn a_wrong_key_or_world_size_is_an_error_at_once() -> Result<()> {
        let t = Instant::now();
        let peers = free_ports(2)?;
        let errors = connect_all(vec![(0, peers.clone(), "one"), (1, peers, "two")]);
        assert!(errors.iter().flatten().any(|e| e.contains("LLM_TP_KEY")), "{errors:?}");
        let peers = free_ports(3)?;
        let errors = connect_all(vec![(0, peers[..2].to_vec(), "")].into_iter().chain([(1, peers, "")]).collect());
        assert!(errors.iter().flatten().filter(|e| e.contains("world size")).count() == 2, "{errors:?}");
        assert!(t.elapsed() < Duration::from_secs(30), "took {:?}", t.elapsed());
        Ok(())
    }

    #[test]
    fn ring_all_reduce_is_exact_and_identical_on_every_rank() -> Result<()> {
        for world in [2usize, 3, 4] {
            let peers = free_ports(world)?;
            let hs: Vec<_> = (0..world)
                .map(|r| {
                    let peers = peers.clone();
                    std::thread::spawn(move || -> Result<Vec<Vec<f32>>> {
                        let (g, _ctl) = TcpGroup::connect(r, &peers, "")?;
                        let mut outs = vec![];
                        // small (inline) and large (threaded) messages
                        for len in [1usize, 7, 1000, 100_003] {
                            let mut b: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37 + r as f32).sin()).collect();
                            g.all_reduce_sum(&mut b)?;
                            outs.push(b);
                        }
                        Ok(outs)
                    })
                })
                .collect();
            let res: Vec<Vec<Vec<f32>>> = hs
                .into_iter()
                .map(|h| h.join().map_err(|_| anyhow!("rank panicked"))?)
                .collect::<Result<_>>()?;
            for (k, len) in [1usize, 7, 1000, 100_003].into_iter().enumerate() {
                for i in (0..len).step_by(97) {
                    let want: f32 = (0..world).map(|r| (i as f32 * 0.37 + r as f32).sin()).sum();
                    assert!((res[0][k][i] - want).abs() < 1e-5);
                }
                for r in 1..world {
                    assert_eq!(res[r][k], res[0][k], "rank {r} differs from rank 0 (world {world})");
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// `cargo test -p llm-cluster --release -- --ignored --nocapture all_reduce_latency`
    #[test]
    #[ignore]
    fn all_reduce_latency() -> Result<()> {
        let peers = tests::free_ports(2)?;
        let hs: Vec<_> = (0..2)
            .map(|r| {
                let peers = peers.clone();
                std::thread::spawn(move || -> Result<()> {
                    let (g, _c) = TcpGroup::connect(r, &peers, "")?;
                    for len in [2560usize, 4096, 2560 * 512] {
                        let mut b = vec![1f32; len];
                        for _ in 0..10 {
                            g.all_reduce_sum(&mut b)?;
                        }
                        let n = 500;
                        let t = Instant::now();
                        for _ in 0..n {
                            g.all_reduce_sum(&mut b)?;
                        }
                        if r == 0 {
                            println!("all-reduce of {len} f32: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for h in hs {
            h.join().map_err(|_| anyhow!("panicked"))??;
        }
        Ok(())
    }
}
