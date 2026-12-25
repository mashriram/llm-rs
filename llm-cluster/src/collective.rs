//! TCP process group for tensor parallelism.
//!
//! Every rank listens on its own address. The ranks form a ring (each one
//! connected to the next) for the all-reduce, and rank 0 additionally holds
//! a control connection to every other rank (see `tp_backend`). Connections
//! are made once and reused for every reduction.
//!
//! The all-reduce is a ring reduce-scatter + all-gather: every element is
//! summed in one fixed rank order and then copied, so all ranks end up with
//! bit-identical results. After any transport error the group is marked
//! broken and every later call fails, because the ranks can no longer be
//! known to be in step.

use anyhow::{anyhow, bail, Context, Result};
use llm_core::tp::Collective;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long a rank waits for its peers to come up.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(300);
/// Longest a rank waits on a peer during a reduction or a command: one
/// layer of the slowest rank, or a whole forward pass for control replies.
pub const IO_TIMEOUT: Duration = Duration::from_secs(600);

const TAG_RING: u8 = b'R';
const TAG_CONTROL: u8 = b'C';
const MAGIC: &[u8; 4] = b"LLTP";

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
    ring: Mutex<Option<(TcpStream, TcpStream)>>,
    broken: AtomicBool,
}

/// The control side of a group: rank 0 talks to every other rank.
pub enum Control {
    Leader(Vec<TcpStream>),
    Worker(TcpStream),
    Single,
}

fn configure(s: &TcpStream) -> Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(IO_TIMEOUT))?;
    s.set_write_timeout(Some(IO_TIMEOUT))?;
    Ok(())
}

fn hello(tag: u8, rank: usize, world: usize) -> [u8; 13] {
    let mut b = [0u8; 13];
    b[..4].copy_from_slice(MAGIC);
    b[4] = tag;
    b[5..9].copy_from_slice(&(rank as u32).to_le_bytes());
    b[9..13].copy_from_slice(&(world as u32).to_le_bytes());
    b
}

fn connect_retry(addr: SocketAddr, deadline: Instant) -> Result<TcpStream> {
    loop {
        match TcpStream::connect(addr) {
            Ok(s) => return Ok(s),
            Err(e) if Instant::now() < deadline => {
                let _ = e;
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(anyhow::Error::new(e).context(format!("tensor parallel: cannot reach rank at {addr}"))),
        }
    }
}

impl TcpGroup {
    /// Joins the group as `rank`; blocks until every connection is up.
    pub fn connect(rank: usize, peers: &[SocketAddr]) -> Result<(std::sync::Arc<Self>, Control)> {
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

        let dialer = std::thread::spawn(move || -> Result<(TcpStream, Vec<TcpStream>)> {
            let mut next = connect_retry(next_addr, deadline)?;
            next.write_all(&hello(TAG_RING, rank, world))?;
            let mut ctl = Vec::new();
            for a in workers {
                let mut s = connect_retry(a, deadline)?;
                s.write_all(&hello(TAG_CONTROL, rank, world))?;
                ctl.push(s);
            }
            Ok((next, ctl))
        });

        let prev_rank = (rank + world - 1) % world;
        let mut prev: Option<TcpStream> = None;
        let mut control: Option<TcpStream> = None;
        let want_control = rank != 0;
        listener.set_nonblocking(true)?;
        while prev.is_none() || (want_control && control.is_none()) {
            if Instant::now() > deadline {
                bail!("tensor parallel: rank {rank} timed out waiting for its peers to connect");
            }
            let (mut s, _) = match listener.accept() {
                Ok(c) => c,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            s.set_nonblocking(false)?;
            s.set_read_timeout(Some(Duration::from_secs(30)))?;
            let mut h = [0u8; 13];
            s.read_exact(&mut h)?;
            if &h[..4] != MAGIC {
                bail!("tensor parallel: unexpected connection on {} (bad handshake)", peers[rank]);
            }
            let (from, w) = (
                u32::from_le_bytes([h[5], h[6], h[7], h[8]]) as usize,
                u32::from_le_bytes([h[9], h[10], h[11], h[12]]) as usize,
            );
            if w != world {
                bail!("tensor parallel: rank {from} was started with world size {w}, this rank with {world}");
            }
            match h[4] {
                TAG_RING if from == prev_rank => prev = Some(s),
                TAG_CONTROL if from == 0 && want_control => control = Some(s),
                t => bail!("tensor parallel: unexpected connection (tag {t}) from rank {from}"),
            }
        }
        let (next, ctl) = dialer.join().map_err(|_| anyhow!("tensor parallel: connect thread panicked"))??;
        let prev = prev.ok_or_else(|| anyhow!("tensor parallel: no ring connection"))?;
        for s in [&next, &prev].into_iter().chain(ctl.iter()).chain(control.iter()) {
            configure(s)?;
        }
        let control = match (rank, control) {
            (0, _) => Control::Leader(ctl),
            (_, Some(c)) => Control::Worker(c),
            (_, None) => bail!("tensor parallel: no control connection"),
        };
        let g = Self { rank, world, ring: Mutex::new(Some((next, prev))), broken: AtomicBool::new(false) };
        Ok((std::sync::Arc::new(g), control))
    }

    fn reduce(&self, buf: &mut [f32]) -> Result<()> {
        let mut guard = self.ring.lock().map_err(|_| anyhow!("tensor parallel: ring lock poisoned"))?;
        let (next, prev) = guard.as_mut().ok_or_else(|| anyhow!("tensor parallel: no ring"))?;
        let (n, r) = (self.world, self.rank);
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
                for v in &buf[s0..s1] {
                    send.extend_from_slice(&v.to_le_bytes());
                }
                recv.resize((r1 - r0) * 4, 0);
                exchange(next, prev, &send, &mut recv)?;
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
        Ok(())
    }
}

/// Send to the next rank while receiving from the previous one. Small
/// messages fit in the socket buffers; large ones send on a helper thread
/// so two ranks writing to each other cannot deadlock.
fn exchange(next: &mut TcpStream, prev: &mut TcpStream, send: &[u8], recv: &mut [u8]) -> Result<()> {
    if send.len() <= 32 * 1024 {
        next.write_all(send)?;
        prev.read_exact(recv)?;
        return Ok(());
    }
    std::thread::scope(|sc| -> Result<()> {
        let h = sc.spawn(|| next.write_all(send));
        let r = prev.read_exact(recv);
        h.join().map_err(|_| anyhow!("tensor parallel: send thread panicked"))??;
        r?;
        Ok(())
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
        self.reduce(buf).inspect_err(|_| self.broken.store(true, Ordering::Release))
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

    #[test]
    fn ring_all_reduce_is_exact_and_identical_on_every_rank() -> Result<()> {
        for world in [2usize, 3, 4] {
            let peers = free_ports(world)?;
            let hs: Vec<_> = (0..world)
                .map(|r| {
                    let peers = peers.clone();
                    std::thread::spawn(move || -> Result<Vec<Vec<f32>>> {
                        let (g, _ctl) = TcpGroup::connect(r, &peers)?;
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
                    let (g, _c) = TcpGroup::connect(r, &peers)?;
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
