//! Portable Vulkan GPU compute kernels via `wgpu` (WGSL).
//!
//! Enables real GPU acceleration on AMD, Intel, Qualcomm/Adreno, and NVIDIA GPUs
//! without requiring CUDA or Metal. Compiled only with `--features vulkan`;
//! non-Vulkan builds compile a zero-cost stub.

use anyhow::Result;

pub mod resident;

/// Summary of a detected Vulkan GPU adapter.
#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub vendor: u32,
    pub backend: String,
    /// A driver that computes on the CPU (Mesa's lavapipe): for tests, and
    /// slower than the CPU backend.
    pub software: bool,
    /// Shares the CPU's memory, as in laptop and phone chips.
    pub integrated: bool,
}

#[cfg(feature = "vulkan")]
mod imp {
    use super::*;
    use anyhow::anyhow;

    const MATMUL_WGSL: &str = r#"
struct Dims { m: u32, n: u32, k: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= dims.m || col >= dims.n) { return; }
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < dims.k; i = i + 1u) {
        acc = acc + a[row * dims.k + i] * b[i * dims.n + col];
    }
    c[row * dims.n + col] = acc;
}
"#;

    const RMSNORM_WGSL: &str = r#"
struct Params { rows: u32, cols: u32, eps: f32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= p.rows) { return; }
    let base = row * p.cols;
    var ss: f32 = 0.0;
    for (var j: u32 = 0u; j < p.cols; j = j + 1u) {
        let v = x[base + j];
        ss = ss + v * v;
    }
    let inv_rms = inverseSqrt(ss / f32(p.cols) + p.eps);
    for (var j: u32 = 0u; j < p.cols; j = j + 1u) {
        y[base + j] = x[base + j] * inv_rms * w[j];
    }
}
"#;

    const SILU_WGSL: &str = r#"
struct Params { len: u32, _p1: u32, _p2: u32, _p3: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) { return; }
    let v = x[i];
    y[i] = v / (1.0 + exp(-v));
}
"#;

    const SOFTMAX_WGSL: &str = r#"
struct Params { rows: u32, cols: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= p.rows) { return; }
    let base = row * p.cols;
    var m: f32 = x[base];
    for (var j: u32 = 1u; j < p.cols; j = j + 1u) {
        m = max(m, x[base + j]);
    }
    var sum: f32 = 0.0;
    for (var j: u32 = 0u; j < p.cols; j = j + 1u) {
        let e = exp(x[base + j] - m);
        y[base + j] = e;
        sum = sum + e;
    }
    for (var j: u32 = 0u; j < p.cols; j = j + 1u) {
        y[base + j] = y[base + j] / sum;
    }
}
"#;

    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct MatmulDims {
        m: u32,
        n: u32,
        k: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct RmsParams {
        rows: u32,
        cols: u32,
        eps: f32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct UnaryParams {
        a: u32,
        b: u32,
        c: u32,
        d: u32,
    }

    use crate::vulkan_quant::{shader_source, VkWeightFormat, GEMV_MAX_M};
    use std::collections::HashMap;

    /// Consecutive rows of a weight in one buffer. A weight larger than the
    /// device can bind at once is held as several of them.
    #[derive(Clone)]
    pub(crate) struct WeightPiece {
        pub buf: wgpu::Buffer,
        /// First output feature (row of the weight) in this piece.
        pub first: usize,
        pub n: usize,
    }

    /// Rows per piece so that each piece, with its spare word, binds within
    /// `limit` bytes; `None` when not even one row does.
    pub(crate) fn rows_per_piece(n: usize, row_bytes: usize, limit: u64) -> Option<usize> {
        /// Largest GEMM tile: whole tiles keep pieces free of ragged edges.
        const TILE: usize = 128;
        let room = usize::try_from(limit / 4 * 4).unwrap_or(usize::MAX).saturating_sub(4);
        let fit = room.checked_div(row_bytes)?;
        match fit {
            0 => None,
            _ if fit >= n => Some(n),
            _ if fit >= TILE => Some(fit / TILE * TILE),
            _ => Some(fit),
        }
    }

    /// A weight resident in device memory in its storage format.
    struct VkWeight {
        pieces: Vec<WeightPiece>,
        fmt: VkWeightFormat,
        n: usize,
        k: usize,
    }

    /// Workgroup grid for a quantized matmul of `n` output features over `m` rows.
    pub(crate) fn qdispatch(kernel: QKernel, fmt: VkWeightFormat, n: usize, m: usize, k: usize) -> (u32, u32, u32) {
        match kernel {
            QKernel::Gemv(_) => {
                let groups = (n as u32).div_ceil(crate::vulkan_quant::gemv_rows(fmt, m, k) as u32);
                let gx = groups.min(65535);
                (gx, groups.div_ceil(gx), (m as u32).div_ceil(GEMV_MAX_M as u32))
            }
            QKernel::Gemm64 => ((n as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
            QKernel::Gemm128 => ((n as u32).div_ceil(128), (m as u32).div_ceil(128), 1),
        }
    }

    /// Uniform parameters of the quantized matmul shaders for one piece of a
    /// weight with `stride` output features in all.
    pub(crate) fn qparams(piece: &WeightPiece, stride: usize, k: usize, m: usize, fmt: VkWeightFormat) -> [u32; 8] {
        [piece.n as u32, k as u32, m as u32, fmt.device_row_bytes(k) as u32, piece.first as u32, stride as u32, 0, 0]
    }

    /// A resident weight as the device executor needs it.
    pub(crate) struct ResidentWeight {
        pub pieces: Vec<WeightPiece>,
        pub fmt: VkWeightFormat,
        pub n: usize,
        pub k: usize,
    }

    /// Grow-only per-call buffers (activations in, results out, readback).
    fn env_usize(key: &str, default: usize) -> usize {
        std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    /// Matmul kernel for a given activation row count.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub(crate) enum QKernel {
        /// GEMV over `M` rows per dispatch z-block.
        Gemv(u32),
        Gemm64,
        Gemm128,
    }

    /// Most weights one [`VulkanContext::matmul_weights`] call accepts.
    pub const MAX_BATCH: usize = 8;

    struct Scratch {
        uni: wgpu::Buffer,
        /// Dispatches `uni` has room for.
        uni_cap: usize,
        x: wgpu::Buffer,
        y: wgpu::Buffer,
        staging: wgpu::Buffer,
        x_cap: u64,
        y_cap: u64,
    }

    pub struct VulkanContext {
        pub info: VulkanDeviceInfo,
        device: wgpu::Device,
        queue: wgpu::Queue,
        /// The driver gave the device up (reset after a hang, unplugged).
        lost: std::sync::atomic::AtomicBool,
        /// Held while an error scope is open, see [`scoped`].
        error_scopes: parking_lot::Mutex<()>,
        matmul_pipeline: wgpu::ComputePipeline,
        rmsnorm_pipeline: wgpu::ComputePipeline,
        silu_pipeline: wgpu::ComputePipeline,
        softmax_pipeline: wgpu::ComputePipeline,
        weights: parking_lot::RwLock<HashMap<String, VkWeight>>,
        weight_bytes: std::sync::atomic::AtomicU64,
        /// (format, is_gemm) -> pipeline, compiled on first use.
        /// Keyed by format, kernel and the GEMV launch shape (lanes, rows).
        qpipelines: parking_lot::Mutex<HashMap<(VkWeightFormat, QKernel, (usize, usize)), wgpu::ComputePipeline>>,
        scratch: parking_lot::Mutex<Option<Scratch>>,
        /// One explicit layout shared by every qmatmul variant (GEMV per M,
        /// GEMM tiles), so a bind group built once works with all of them.
        qbind_layout: wgpu::BindGroupLayout,
        qpipeline_layout: wgpu::PipelineLayout,
        max_binding: u64,
        /// Largest single buffer the device allows (scratch buffers are capped by it).
        max_buffer: u64,
        /// Largest m run as blocked GEMV (`LLM_VULKAN_GEMV_MAX_M`); above it, tiled GEMM.
        gemv_max_m: usize,
        /// Smallest m using the 128x128 GEMM tile (`LLM_VULKAN_GEMM128_MIN_M`).
        gemm128_min_m: usize,
    }

    fn run_sync<F: std::future::Future>(fut: F) -> Result<F::Output> {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            Ok(tokio::task::block_in_place(|| handle.block_on(fut)))
        } else {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| anyhow!("failed to create a tokio runtime for Vulkan init: {e}"))?;
            Ok(rt.block_on(fut))
        }
    }

    /// Runs `f` and returns the first error the device reports meanwhile (out
    /// of memory, invalid use). wgpu hands an error outside a scope to its
    /// default handler, which panics, and that would end the engine thread.
    /// Scopes nest per device, not per thread: callers hold a lock.
    fn scoped<T>(device: &wgpu::Device, f: impl FnOnce() -> Result<T>) -> Result<T> {
        use wgpu::ErrorFilter as F;
        for filter in [F::Internal, F::Validation, F::OutOfMemory] {
            device.push_error_scope(filter);
        }
        let out = f();
        let mut found = None;
        for _ in 0..3 {
            // Ready at once on native backends.
            let mut scope = std::pin::pin!(device.pop_error_scope());
            let polled = std::future::Future::poll(scope.as_mut(), &mut std::task::Context::from_waker(std::task::Waker::noop()));
            if let std::task::Poll::Ready(Some(e)) = polled {
                found = found.or(Some(e));
            }
        }
        match found {
            Some(e) => Err(anyhow!("Vulkan device error: {e}")),
            None => out,
        }
    }

    /// Reads wgpu's own switches too: a driver that has not passed Vulkan's
    /// conformance tests yet, as for the newest Adreno GPUs, is left out unless
    /// `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1` is set.
    ///
    /// One for the whole program: the system's Vulkan loader crashes when two
    /// threads start it at the same moment.
    fn instance() -> &'static wgpu::Instance {
        static INSTANCE: std::sync::OnceLock<wgpu::Instance> = std::sync::OnceLock::new();
        INSTANCE.get_or_init(|| {
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                flags: wgpu::InstanceFlags::default().with_env(),
                ..Default::default()
            })
        })
    }

    const GPU_LOST: &str = "the GPU stopped responding and its driver reset it; restart llm to use it again";

    impl VulkanContext {
        /// [`scoped`] on this context's device. Not to be nested.
        pub(crate) fn checked<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
            let _one = self.error_scopes.lock();
            if self.lost.load(std::sync::atomic::Ordering::Acquire) {
                return Err(anyhow!(GPU_LOST));
            }
            scoped(&self.device, f)
        }

        /// Waits for the submitted work and maps `slice` for reading.
        pub(crate) fn map_when_done(&self, slice: &wgpu::BufferSlice<'_>) -> Result<()> {
            use std::sync::mpsc::TryRecvError;
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            loop {
                // wgpu panics here when the driver has reset the device. That
                // would end the engine thread and leave its callers waiting.
                let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.device.poll(wgpu::PollType::Wait)));
                match rx.try_recv() {
                    Ok(res) => return res.map_err(|e| anyhow!("Vulkan buffer map failed: {e:?}")),
                    // A wait ends after a minute even if the device still works.
                    Err(TryRecvError::Empty) if matches!(polled, Ok(Ok(_) | Err(wgpu::PollError::Timeout))) => {}
                    _ => {
                        self.lost.store(true, std::sync::atomic::Ordering::Release);
                        return Err(anyhow!(GPU_LOST));
                    }
                }
            }
        }

        /// A device buffer, or why the device cannot provide it.
        pub(crate) fn new_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> Result<wgpu::Buffer> {
            // Checked before anyone maps it: mapping a buffer that was never
            // allocated is a fatal error in wgpu.
            self.checked(|| Ok(self.device.create_buffer(desc)))
                .map_err(|e| e.context(format!("allocating {} bytes for {}", desc.size, desc.label.unwrap_or("a buffer"))))
        }

        /// A buffer holding `contents`.
        pub(crate) fn buffer_of(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> Result<wgpu::Buffer> {
            let size = (contents.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT).max(wgpu::COPY_BUFFER_ALIGNMENT);
            let buf = self.new_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: true })?;
            buf.slice(..).get_mapped_range_mut()[..contents.len()].copy_from_slice(contents);
            buf.unmap();
            Ok(buf)
        }

        /// Probe whether a real Vulkan GPU adapter is available on this machine.
        pub fn detect_adapter() -> Option<VulkanDeviceInfo> {
            let instance = instance();
            let adapter = run_sync(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .ok()?
            .ok()?;
            let info = adapter.get_info();
            Some(VulkanDeviceInfo {
                name: info.name,
                vendor: info.vendor,
                backend: format!("{:?}", info.backend),
                software: info.device_type == wgpu::DeviceType::Cpu,
                integrated: info.device_type == wgpu::DeviceType::IntegratedGpu,
            })
        }

        /// Initialize a Vulkan GPU compute context and compile all WGSL pipelines.
        pub fn try_new() -> Result<Self> {
            let instance = instance();
            let adapter = run_sync(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))?
            .map_err(|e| anyhow!("No Vulkan GPU adapter found: {e:?}"))?;
            let adapter_info = adapter.get_info();
            // The adapter's real limits (WebGPU defaults cap a storage
            // binding at 128 MiB, smaller than many embedding/lm_head tensors).
            let limits = adapter.limits();
            let max_binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
            // For testing on a large GPU what a small one does.
            let max_binding = max_binding.min(env_usize("LLM_VULKAN_MAX_BINDING", usize::MAX) as u64);
            let limits_max_buffer = limits.max_buffer_size;
            let (device, queue) = run_sync(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("llm-rs-vulkan"),
                required_limits: limits,
                ..Default::default()
            }))?
            .map_err(|e| anyhow!("Failed to create Vulkan device: {e}"))?;

            let qbind_layout = {
                use wgpu::{BindGroupLayoutEntry as E, BindingType as B, BufferBindingType as T, ShaderStages as S};
                let entry = |binding, ty| E { binding, visibility: S::COMPUTE, ty: B::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("qmatmul_layout"),
                    entries: &[
                        entry(0, T::Uniform),
                        entry(1, T::Storage { read_only: true }),
                        entry(2, T::Storage { read_only: true }),
                        entry(3, T::Storage { read_only: false }),
                    ],
                })
            };
            let qpipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("qmatmul_pipeline_layout"),
                bind_group_layouts: &[&qbind_layout],
                push_constant_ranges: &[],
            });

            let make_pipeline = |label: &str, src: &str| {
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

            let [matmul_pipeline, rmsnorm_pipeline, silu_pipeline, softmax_pipeline] = scoped(&device, || {
                Ok([("matmul", MATMUL_WGSL), ("rmsnorm", RMSNORM_WGSL), ("silu", SILU_WGSL), ("softmax", SOFTMAX_WGSL)]
                    .map(|(label, src)| make_pipeline(label, src)))
            })?;

            Ok(Self {
                info: VulkanDeviceInfo {
                    name: adapter_info.name,
                    vendor: adapter_info.vendor,
                    backend: format!("{:?}", adapter_info.backend),
                    software: adapter_info.device_type == wgpu::DeviceType::Cpu,
                    integrated: adapter_info.device_type == wgpu::DeviceType::IntegratedGpu,
                },
                device,
                queue,
                lost: std::sync::atomic::AtomicBool::new(false),
                error_scopes: parking_lot::Mutex::new(()),
                matmul_pipeline,
                rmsnorm_pipeline,
                silu_pipeline,
                softmax_pipeline,
                weights: parking_lot::RwLock::new(HashMap::new()),
                weight_bytes: std::sync::atomic::AtomicU64::new(0),
                qpipelines: parking_lot::Mutex::new(HashMap::new()),
                scratch: parking_lot::Mutex::new(None),
                qbind_layout,
                qpipeline_layout,
                max_binding,
                max_buffer: limits_max_buffer,
                gemv_max_m: env_usize("LLM_VULKAN_GEMV_MAX_M", 16),
                gemm128_min_m: env_usize("LLM_VULKAN_GEMM128_MIN_M", 128),
            })
        }

        /// Upload weight `name` (`[n, k]`, rows of `fmt` blocks in `bytes`)
        /// into persistent device memory, in as many pieces as the device's
        /// binding limit requires. Called once at load; matmuls then move
        /// only activations.
        pub fn upload_weight(&self, name: &str, fmt: VkWeightFormat, bytes: &[u8], n: usize, k: usize) -> Result<()> {
            self.upload_weight_within(name, fmt, bytes, n, k, self.max_binding)
        }

        /// [`Self::upload_weight`] with pieces of at most `limit` bytes (or
        /// the device's binding limit, if smaller).
        pub fn upload_weight_within(&self, name: &str, fmt: VkWeightFormat, bytes: &[u8], n: usize, k: usize, limit: u64) -> Result<()> {
            let (be, _) = fmt.block();
            if n == 0 || k == 0 {
                return Err(anyhow!("vulkan weight {name}: empty shape [{n}, {k}]"));
            }
            if k % be != 0 {
                return Err(anyhow!("vulkan weight {name}: k={k} not a multiple of the {fmt:?} block ({be})"));
            }
            let need = fmt.row_bytes(k) * n;
            if bytes.len() < need {
                return Err(anyhow!("vulkan weight {name}: {} bytes < {need} for [{n}, {k}] {fmt:?}", bytes.len()));
            }
            let limit = limit.min(self.max_binding);
            let (src_row, dev_row) = (fmt.row_bytes(k), fmt.device_row_bytes(k));
            let rows = rows_per_piece(n, dev_row, limit)
                .ok_or_else(|| anyhow!("vulkan weight {name}: one row ({dev_row} bytes) exceeds the device's {limit}-byte binding limit"))?;
            let mut pieces = Vec::with_capacity(n.div_ceil(rows));
            let mut total = 0u64;
            for first in (0..n).step_by(rows) {
                let pn = rows.min(n - first);
                let dev_need = dev_row * pn;
                // One spare word: unaligned shader reads load the following word.
                let padded = (dev_need + 4).next_multiple_of(4) as u64;
                let buf = self.new_buffer(&wgpu::BufferDescriptor {
                    label: Some(name),
                    size: padded,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: true,
                })?;
                {
                    let mut view = buf.slice(..).get_mapped_range_mut();
                    fmt.to_device_layout(&bytes[first * src_row..(first + pn) * src_row], &mut view[..dev_need]);
                }
                buf.unmap();
                total += padded;
                pieces.push(WeightPiece { buf, first, n: pn });
            }
            self.weight_bytes.fetch_add(total, std::sync::atomic::Ordering::Relaxed);
            self.weights.write().insert(name.to_string(), VkWeight { pieces, fmt, n, k });
            Ok(())
        }

        /// Whether `name` is resident on the device.
        pub(crate) fn device(&self) -> &wgpu::Device {
            &self.device
        }

        pub(crate) fn queue(&self) -> &wgpu::Queue {
            &self.queue
        }

        pub(crate) fn max_binding(&self) -> u64 {
            self.max_binding
        }

        pub(crate) fn qbind_layout(&self) -> &wgpu::BindGroupLayout {
            &self.qbind_layout
        }

        pub(crate) fn resident_weight(&self, name: &str) -> Option<ResidentWeight> {
            self.weights.read().get(name).map(|w| ResidentWeight { pieces: w.pieces.clone(), fmt: w.fmt, n: w.n, k: w.k })
        }

        /// Pipeline and grid for a quantized matmul over `m` activation rows.
        pub(crate) fn qmatmul_kernel(&self, fmt: VkWeightFormat, n: usize, k: usize, m: usize) -> (wgpu::ComputePipeline, (u32, u32, u32)) {
            let kernel = self.kernel_for(m);
            (self.qpipeline(fmt, kernel, k), qdispatch(kernel, fmt, n, m, k))
        }

        pub fn has_weight(&self, name: &str) -> bool {
            self.weights.read().contains_key(name)
        }

        /// Bytes of device memory held by resident weights.
        pub fn weight_bytes(&self) -> u64 {
            self.weight_bytes.load(std::sync::atomic::Ordering::Relaxed)
        }

        /// `[n, k]` of resident weight `name`.
        pub fn weight_shape(&self, name: &str) -> Option<(usize, usize)> {
            self.weights.read().get(name).map(|w| (w.n, w.k))
        }

        fn qpipeline(&self, fmt: VkWeightFormat, kernel: QKernel, k: usize) -> wgpu::ComputePipeline {
            let shape = match kernel {
                QKernel::Gemv(m) => crate::vulkan_quant::gemv_shape(fmt, m as usize, k),
                _ => (0, 0),
            };
            let mut c = self.qpipelines.lock();
            c.entry((fmt, kernel, shape))
                .or_insert_with(|| {
                    let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("qmatmul"),
                        source: wgpu::ShaderSource::Wgsl(shader_source(fmt).into()),
                    });
                    let (entry, m) = match kernel {
                        QKernel::Gemv(m) => ("gemv", m),
                        QKernel::Gemm64 => ("gemm", 1),
                        QKernel::Gemm128 => ("gemm128", 1),
                    };
                    // `R` exists only in the dedicated GEMV modules (an
                    // override a module doesn't declare is an error).
                    let mut constants = vec![("M", f64::from(m))];
                    if matches!(kernel, QKernel::Gemv(_)) && crate::vulkan_quant::special_gemv(fmt).is_some() {
                        constants.push(("L", shape.0 as f64));
                        constants.push(("R", shape.1 as f64));
                    }
                    self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("qmatmul"),
                        layout: Some(&self.qpipeline_layout),
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &constants,
                            ..Default::default()
                        },
                        cache: None,
                    })
                })
                .clone()
        }

        pub(crate) fn kernel_for(&self, m: usize) -> QKernel {
            if m <= GEMV_MAX_M {
                QKernel::Gemv(m as u32)
            } else if m <= self.gemv_max_m {
                QKernel::Gemv(GEMV_MAX_M as u32)
            } else if m < self.gemm128_min_m {
                QKernel::Gemm64
            } else {
                QKernel::Gemm128
            }
        }

        /// `y [m, n] = x [m, k] @ W^T` for resident weight `name`: GEMV for
        /// up to `GEMV_MAX_M` rows, tiled GEMM above.
        pub fn matmul_weight(&self, name: &str, x: &[f32], m: usize) -> Result<Vec<f32>> {
            let mut out = self.matmul_weights(&[name], x, m)?;
            out.pop().ok_or_else(|| anyhow!("vulkan matmul {name}: no output"))
        }

        /// [`Self::matmul_weight`] for several resident weights sharing the
        /// same input (e.g. Q/K/V, gate/up): one upload of `x`, one dispatch
        /// per weight, one submit and one readback for all outputs.
        pub fn matmul_weights(&self, names: &[&str], x: &[f32], m: usize) -> Result<Vec<Vec<f32>>> {
            const ALIGN: u64 = 256; // >= every device's storage/uniform offset alignment
            const QPARAM_BYTES: u64 = std::mem::size_of::<[u32; 8]>() as u64;
            if names.is_empty() || names.len() > MAX_BATCH {
                return Err(anyhow!("vulkan matmul batch of {} weights (1..={MAX_BATCH})", names.len()));
            }
            // Drivers reset a GPU that works on one job for seconds.
            const MAX_ROWS: usize = 512;
            if m > MAX_ROWS && x.len() % m == 0 {
                let k = x.len() / m;
                let mut out: Vec<Vec<f32>> = vec![Vec::new(); names.len()];
                for rows in x.chunks(MAX_ROWS * k.max(1)) {
                    for (all, part) in out.iter_mut().zip(self.matmul_weights(names, rows, rows.len() / k.max(1))?) {
                        all.extend(part);
                    }
                }
                return Ok(out);
            }
            let ws = self.weights.read();
            let mut plan = Vec::with_capacity(names.len());
            let mut y_total = 0u64;
            for &name in names {
                let w = ws.get(name).ok_or_else(|| anyhow!("vulkan weight {name} is not resident"))?;
                if m == 0 || x.len() != m * w.k {
                    return Err(anyhow!("vulkan matmul {name}: x has {} values, expected {m} x {}", x.len(), w.k));
                }
                let bytes = (m * w.n * 4) as u64;
                if bytes > self.max_binding {
                    return Err(anyhow!("vulkan matmul {name}: {m} rows exceed the device binding limit"));
                }
                plan.push((w, y_total, bytes));
                y_total = (y_total + bytes).next_multiple_of(ALIGN);
            }
            let x_bytes = (x.len() * 4) as u64;
            if x_bytes > self.max_binding {
                return Err(anyhow!("vulkan matmul: {m} input rows exceed the device binding limit"));
            }
            if y_total > self.max_buffer {
                return Err(anyhow!("vulkan matmul: {y_total} output bytes exceed the device buffer limit"));
            }
            let kernel = self.kernel_for(m);
            // One dispatch per piece; the pieces of a weight share its output.
            let runs: Vec<(&VkWeight, &WeightPiece, u64, u64)> =
                plan.iter().flat_map(|&(w, off, bytes)| w.pieces.iter().map(move |p| (w, p, off, bytes))).collect();
            let mut sguard = self.scratch.lock();
            let need_new = sguard.as_ref().is_none_or(|s| s.x_cap < x_bytes || s.y_cap < y_total || s.uni_cap < runs.len());
            if need_new {
                let (old_x, old_y) = sguard.as_ref().map_or((0, 0), |s| (s.x_cap, s.y_cap));
                // Grow by doubling, but never past what the device can allocate.
                let x_cap = x_bytes.max(old_x).next_power_of_two().min(self.max_buffer);
                let y_cap = y_total.max(old_y).next_power_of_two().min(self.max_buffer);
                let mk = |label, size, usage| {
                    self.new_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
                };
                use wgpu::BufferUsages as U;
                let uni_cap = runs.len().max(MAX_BATCH).max(sguard.as_ref().map_or(0, |s| s.uni_cap));
                *sguard = Some(Scratch {
                    uni: mk("qparams", ALIGN * uni_cap as u64, U::UNIFORM | U::COPY_DST)?,
                    uni_cap,
                    x: mk("qx", x_cap, U::STORAGE | U::COPY_DST)?,
                    y: mk("qy", y_cap, U::STORAGE | U::COPY_SRC)?,
                    staging: mk("qstaging", y_cap, U::MAP_READ | U::COPY_DST)?,
                    x_cap,
                    y_cap,
                });
            }
            let s = sguard.as_ref().ok_or_else(|| anyhow!("vulkan scratch missing"))?;
            self.checked(|| {
                let mut uni = vec![0u8; ALIGN as usize * runs.len()];
                for (i, (w, piece, _, _)) in runs.iter().enumerate() {
                    let params = qparams(piece, w.n, w.k, m, w.fmt);
                    let o = i * ALIGN as usize;
                    uni[o..o + QPARAM_BYTES as usize].copy_from_slice(bytemuck::bytes_of(&params));
                }
                self.queue.write_buffer(&s.uni, 0, &uni);
                self.queue.write_buffer(&s.x, 0, bytemuck::cast_slice(x));
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for (i, (w, piece, y_off, y_bytes)) in runs.iter().enumerate() {
                        let pipe = self.qpipeline(w.fmt, kernel, w.k);
                        fn bind(buf: &wgpu::Buffer, offset: u64, size: u64) -> wgpu::BindingResource<'_> {
                            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: buf, offset, size: std::num::NonZeroU64::new(size) })
                        }
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("qmatmul_bg"),
                            layout: &pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: bind(&s.uni, i as u64 * ALIGN, QPARAM_BYTES) },
                                wgpu::BindGroupEntry { binding: 1, resource: piece.buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: bind(&s.x, 0, x_bytes) },
                                wgpu::BindGroupEntry { binding: 3, resource: bind(&s.y, *y_off, *y_bytes) },
                            ],
                        });
                        pass.set_pipeline(&pipe);
                        pass.set_bind_group(0, &bg, &[]);
                        let (gx, gy, gz) = qdispatch(kernel, w.fmt, piece.n, m, w.k);
                        pass.dispatch_workgroups(gx, gy, gz);
                    }
                }
                enc.copy_buffer_to_buffer(&s.y, 0, &s.staging, 0, y_total);
                self.queue.submit(Some(enc.finish()));
                let slice = s.staging.slice(..y_total);
                self.map_when_done(&slice)?;
                let out = {
                    let view = slice.get_mapped_range();
                    plan.iter()
                        .map(|(_, o, b)| bytemuck::cast_slice::<u8, f32>(&view[*o as usize..(*o + *b) as usize]).to_vec())
                        .collect()
                };
                s.staging.unmap();
                Ok(out)
            })
        }

        #[cfg(test)]
        pub(crate) fn clear_weights(&self) {
            self.weights.write().clear();
            self.weight_bytes.store(0, std::sync::atomic::Ordering::Relaxed);
        }

        /// Storage formats of the resident weights.
        pub fn resident_formats(&self) -> Vec<VkWeightFormat> {
            let mut f: Vec<VkWeightFormat> = self.weights.read().values().map(|w| w.fmt).collect();
            f.sort_by_key(|x| *x as u8);
            f.dedup();
            f
        }

        /// Compiles both GEMM tiles and every GEMV specialisation for `fmt`
        /// up front, so first-token latency doesn't include shader builds.
        pub fn warm_pipelines(&self, fmt: VkWeightFormat) -> Result<()> {
            // GEMV pipelines depend on k (launch shape): one per distinct k
            // among this format's resident weights.
            let mut ks: Vec<usize> = self.weights.read().values().filter(|w| w.fmt == fmt).map(|w| w.k).collect();
            ks.sort_unstable();
            ks.dedup();
            self.checked(|| {
                for &k in &ks {
                    for m in 1..=GEMV_MAX_M as u32 {
                        let _ = self.qpipeline(fmt, QKernel::Gemv(m), k);
                    }
                }
                let _ = self.qpipeline(fmt, QKernel::Gemm64, 0);
                let _ = self.qpipeline(fmt, QKernel::Gemm128, 0);
                Ok(())
            })
        }

        fn readback_f32(&self, out_buf: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
            let byte_len = (count * std::mem::size_of::<f32>()) as u64;
            let staging = self.new_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })?;
            self.checked(|| {
                let mut enc = self.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(out_buf, 0, &staging, 0, byte_len);
                self.queue.submit(Some(enc.finish()));

                let slice = staging.slice(..);
                self.map_when_done(&slice)?;
                let data = slice.get_mapped_range();
                let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
                drop(data);
                staging.unmap();
                Ok(out)
            })
        }

        /// Execute `C = A @ B` (`[m, k] @ [k, n] -> [m, n]`) on the Vulkan GPU.
        pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
            let dims = MatmulDims { m: m as u32, n: n as u32, k: k as u32, _pad: 0 };
            let u_buf = self.buffer_of("dims", bytemuck::bytes_of(&dims), wgpu::BufferUsages::UNIFORM)?;
            let a_buf = self.buffer_of("a", bytemuck::cast_slice(a), wgpu::BufferUsages::STORAGE)?;
            let b_buf = self.buffer_of("b", bytemuck::cast_slice(b), wgpu::BufferUsages::STORAGE)?;
            let c_buf = self.new_buffer(&wgpu::BufferDescriptor {
                label: Some("c"),
                size: (m * n * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })?;
            self.checked(|| {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("matmul_bg"),
                    layout: &self.matmul_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
                    ],
                });
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.matmul_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1);
                }
                self.queue.submit(Some(enc.finish()));
                Ok(())
            })?;
            self.readback_f32(&c_buf, m * n)
        }

        /// Execute row-wise RMSNorm on `[rows, cols]` on the Vulkan GPU.
        pub fn rmsnorm(&self, x: &[f32], w: &[f32], rows: usize, cols: usize, eps: f32) -> Result<Vec<f32>> {
            let params = RmsParams { rows: rows as u32, cols: cols as u32, eps, _pad: 0 };
            let u_buf = self.buffer_of("params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM)?;
            let x_buf = self.buffer_of("x", bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE)?;
            let w_buf = self.buffer_of("w", bytemuck::cast_slice(w), wgpu::BufferUsages::STORAGE)?;
            let y_buf = self.new_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size: (rows * cols * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })?;
            self.checked(|| {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rmsnorm_bg"),
                    layout: &self.rmsnorm_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: w_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: y_buf.as_entire_binding() },
                    ],
                });
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rmsnorm_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((rows as u32).div_ceil(64), 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                Ok(())
            })?;
            self.readback_f32(&y_buf, rows * cols)
        }

        /// Execute elementwise SiLU (`x * sigmoid(x)`) on the Vulkan GPU.
        pub fn silu(&self, x: &[f32]) -> Result<Vec<f32>> {
            let params = UnaryParams { a: x.len() as u32, b: 0, c: 0, d: 0 };
            let u_buf = self.buffer_of("params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM)?;
            let x_buf = self.buffer_of("x", bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE)?;
            let y_buf = self.new_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size: (x.len() * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })?;
            self.checked(|| {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("silu_bg"),
                    layout: &self.silu_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: y_buf.as_entire_binding() },
                    ],
                });
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.silu_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((x.len() as u32).div_ceil(256), 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                Ok(())
            })?;
            self.readback_f32(&y_buf, x.len())
        }

        /// Execute numerically-stable row softmax on `[rows, cols]` on the Vulkan GPU.
        pub fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
            let params = UnaryParams { a: rows as u32, b: cols as u32, c: 0, d: 0 };
            let u_buf = self.buffer_of("params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM)?;
            let x_buf = self.buffer_of("x", bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE)?;
            let y_buf = self.new_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size: (rows * cols * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })?;
            self.checked(|| {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("softmax_bg"),
                    layout: &self.softmax_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: y_buf.as_entire_binding() },
                    ],
                });
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.softmax_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((rows as u32).div_ceil(64), 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                Ok(())
            })?;
            self.readback_f32(&y_buf, rows * cols)
        }
    }
}

#[cfg(not(feature = "vulkan"))]
mod imp {
    use super::*;

    /// Most weights one `VulkanContext::matmul_weights` call accepts.
    pub const MAX_BATCH: usize = 8;

    pub struct VulkanContext {
        pub info: VulkanDeviceInfo,
    }

    impl VulkanContext {
        pub fn detect_adapter() -> Option<VulkanDeviceInfo> {
            None
        }

        pub fn try_new() -> Result<Self> {
            Err(anyhow::anyhow!(
                "Vulkan backend was not compiled in; rebuild with `--features vulkan`"
            ))
        }

        pub fn matmul(&self, _a: &[f32], _b: &[f32], _m: usize, _k: usize, _n: usize) -> Result<Vec<f32>> {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }

        pub fn rmsnorm(&self, _x: &[f32], _w: &[f32], _rows: usize, _cols: usize, _eps: f32) -> Result<Vec<f32>> {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }

        pub fn silu(&self, _x: &[f32]) -> Result<Vec<f32>> {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }

        pub fn softmax(&self, _x: &[f32], _rows: usize, _cols: usize) -> Result<Vec<f32>> {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }

        pub fn upload_weight(
            &self,
            _name: &str,
            _fmt: crate::vulkan_quant::VkWeightFormat,
            _bytes: &[u8],
            _n: usize,
            _k: usize,
        ) -> Result<()> {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }

        pub fn has_weight(&self, _name: &str) -> bool {
            false
        }

        pub fn weight_bytes(&self) -> u64 {
            0
        }

        pub fn weight_shape(&self, _name: &str) -> Option<(usize, usize)> {
            None
        }

        pub fn matmul_weights(&self, _names: &[&str], _x: &[f32], _m: usize) -> Result<Vec<Vec<f32>>> {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }

        pub fn warm_pipelines(&self, _fmt: crate::vulkan_quant::VkWeightFormat) -> Result<()> {
            Ok(())
        }

        pub fn resident_formats(&self) -> Vec<crate::vulkan_quant::VkWeightFormat> {
            Vec::new()
        }

        pub fn matmul_weight(&self, _name: &str, _x: &[f32], _m: usize) -> Result<Vec<f32>> {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }
    }
}

pub use imp::{VulkanContext, MAX_BATCH as VK_MATMUL_MAX_BATCH};

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use crate::vulkan_quant::VkWeightFormat;
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    /// Persistent quantized weights: GEMV (m <= 8) and tiled GEMM (m > 8,
    /// ragged tiles) match candle's dequantize + matmul for every format.
    /// Skips when the machine has no Vulkan adapter.
    #[test]
    fn resident_quantized_matmul_matches_dequantized_reference() {
        let Ok(vk) = VulkanContext::try_new() else {
            // CI sets LLM_REQUIRE_VULKAN (lavapipe) so a broken driver
            // install fails instead of silently skipping.
            assert!(std::env::var_os("LLM_REQUIRE_VULKAN").is_none(), "LLM_REQUIRE_VULKAN set but no Vulkan adapter");
            eprintln!("no Vulkan adapter: skipping");
            return;
        };
        eprintln!("Vulkan adapter: {} ({})", vk.info.name, vk.info.backend);
        let cpu = Device::Cpu;
        let (n, k) = (100usize, 512usize);
        let w = Tensor::randn(0f32, 1.0, (n, k), &cpu).unwrap();
        for dt in [
            GgmlDType::F16,
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let q = QTensor::quantize(&w, dt).unwrap();
            let fmt = VkWeightFormat::from_ggml(dt).unwrap();
            let name = format!("w_{dt:?}");
            vk.upload_weight(&name, fmt, &q.data().unwrap(), n, k).unwrap();
            let wd = q.dequantize(&cpu).unwrap();
            for m in [1usize, 3, 8, 13, 70, 200] {
                let x = Tensor::randn(0f32, 1.0, (m, k), &cpu).unwrap();
                let want: Vec<f32> = x.matmul(&wd.t().unwrap()).unwrap().flatten_all().unwrap().to_vec1().unwrap();
                let xs: Vec<f32> = x.flatten_all().unwrap().to_vec1().unwrap();
                let got = vk.matmul_weight(&name, &xs, m).unwrap();
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
                assert!(diff <= 1e-3 * scale, "{dt:?} m={m}: max diff {diff} (scale {scale})");
            }
        }
        // Long rows take the 32-lane launch shape of the dedicated GEMVs
        // (k > 4096; 18 superblocks, not a multiple of the lane groups).
        let (n2, k2) = (40usize, 4608usize);
        let w2 = Tensor::randn(0f32, 1.0, (n2, k2), &cpu).unwrap();
        for dt in [GgmlDType::Q4K, GgmlDType::Q6K] {
            let q = QTensor::quantize(&w2, dt).unwrap();
            let name = format!("long_{dt:?}");
            vk.upload_weight(&name, VkWeightFormat::from_ggml(dt).unwrap(), &q.data().unwrap(), n2, k2).unwrap();
            let wd = q.dequantize(&cpu).unwrap();
            for m in [1usize, 3, 8] {
                let x = Tensor::randn(0f32, 1.0, (m, k2), &cpu).unwrap();
                let want: Vec<f32> = x.matmul(&wd.t().unwrap()).unwrap().flatten_all().unwrap().to_vec1().unwrap();
                let got = vk.matmul_weight(&name, &x.flatten_all().unwrap().to_vec1::<f32>().unwrap(), m).unwrap();
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
                assert!(diff <= 1e-3 * scale, "{dt:?} k={k2} m={m}: max diff {diff} (scale {scale})");
            }
        }
        // One batched submit returns exactly what the single calls do.
        let names = ["w_Q8_0", "w_Q4K", "w_Q6K"];
        for m in [1usize, 13, 70] {
            let xs: Vec<f32> = Tensor::randn(0f32, 1.0, (m, k), &cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let batched = vk.matmul_weights(&names, &xs, m).unwrap();
            for (name, got) in names.iter().zip(&batched) {
                assert_eq!(got, &vk.matmul_weight(name, &xs, m).unwrap(), "{name} m={m}");
            }
        }
    }

    #[test]
    fn pieces_fit_the_binding_limit() {
        use super::imp::rows_per_piece;
        assert_eq!(rows_per_piece(100, 64, 1 << 20), Some(100));
        assert_eq!(rows_per_piece(100, 64, 6404), Some(100));
        assert_eq!(rows_per_piece(100, 64, 6403), Some(99)); // no room for the spare word
        assert_eq!(rows_per_piece(100, 64, 63), None);
        // Qwen3-0.6B's F16 lm_head on a device that binds 128 MiB.
        assert_eq!(rows_per_piece(151_936, 2048, 1 << 27), Some(65_408));
    }

    /// A weight in several pieces gives exactly what it gives in one, in
    /// every format and kernel, alone and in a batch with others.
    #[test]
    fn weights_in_pieces_match_whole_weights() {
        let Ok(vk) = VulkanContext::try_new() else {
            assert!(std::env::var_os("LLM_REQUIRE_VULKAN").is_none(), "LLM_REQUIRE_VULKAN set but no Vulkan adapter");
            return;
        };
        let cpu = Device::Cpu;
        let (n, k) = (300usize, 512usize);
        let w = Tensor::randn(0f32, 1.0, (n, k), &cpu).unwrap();
        for dt in [
            GgmlDType::F16,
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let fmt = VkWeightFormat::from_ggml(dt).unwrap();
            let data = QTensor::quantize(&w, dt).unwrap();
            let data = data.data().unwrap();
            vk.upload_weight("whole", fmt, &data, n, k).unwrap();
            // 128-row pieces, and 33-row ones: more pieces than a batch has weights.
            for (name, rows) in [("tiles", 128usize), ("ragged", 33)] {
                let limit = (rows * fmt.device_row_bytes(k) + 4).next_multiple_of(4) as u64;
                vk.upload_weight_within(name, fmt, &data, n, k, limit).unwrap();
                let pieces = vk.resident_weight(name).unwrap().pieces;
                assert_eq!(pieces.len(), n.div_ceil(rows));
                assert!(pieces.iter().all(|p| p.buf.size() <= limit));
            }
            for m in [1usize, 3, 8, 13, 70, 200] {
                let x: Vec<f32> = Tensor::randn(0f32, 1.0, m * k, &cpu).unwrap().to_vec1().unwrap();
                let got = vk.matmul_weights(&["whole", "tiles", "ragged"], &x, m).unwrap();
                assert_eq!(got[0], got[1], "{dt:?} m={m}: 128-row pieces");
                assert_eq!(got[0], got[2], "{dt:?} m={m}: 33-row pieces");
            }
        }
    }

    /// Timing probe (run with --ignored --nocapture): per-call cost split.
    #[test]
    #[ignore]
    fn probe_call_overhead() {
        let Ok(vk) = VulkanContext::try_new() else { return };
        let cpu = Device::Cpu;
        for (dt, n, k) in [(GgmlDType::Q8_0, 9728usize, 2560usize), (GgmlDType::F16, 9728, 2560), (GgmlDType::Q4K, 4096, 2560), (GgmlDType::Q4K, 9728, 2560), (GgmlDType::Q6K, 9728, 2560)] {
            let w = Tensor::randn(0f32, 1.0, (n, k), &cpu).unwrap();
            let q = QTensor::quantize(&w, dt).unwrap();
            let name = format!("p{n}x{k}");
            vk.clear_weights();
            vk.upload_weight(&name, VkWeightFormat::from_ggml(dt).unwrap(), &q.data().unwrap(), n, k).unwrap();
            for m in [1usize, 8, 13, 16, 32, 64, 128, 512] {
                let xs = vec![0.5f32; m * k];
                let _ = vk.matmul_weight(&name, &xs, m).unwrap();
                let it = 20;
                let t = std::time::Instant::now();
                for _ in 0..it { let _ = vk.matmul_weight(&name, &xs, m).unwrap(); }
                let ms = t.elapsed().as_secs_f64() * 1e3 / it as f64;
                let gbs = vk.weight_bytes() as f64 / 1e6 / ms; // resident bytes of this weight only
                eprintln!("[{dt:?} {n}x{k}] m={m} {:?}: {ms:.3} ms/call  {:.0} GFLOP/s  {gbs:.0} GB/s", vk.kernel_for(m), 2.0 * (n * k * m) as f64 / 1e6 / ms);
            }
        }
    }

    /// A buffer the device cannot provide is an error, not a panic in wgpu's
    /// default handler, and the context works on. An exbibyte is refused at
    /// once, so the test takes no memory.
    #[test]
    fn a_refused_buffer_is_an_error() {
        let Ok(vk) = VulkanContext::try_new() else { return };
        eprintln!("adapter: {} (buffers up to {} bytes)", vk.info.name, vk.device().limits().max_buffer_size);
        use wgpu::BufferUsages as U;
        for (label, size, usage) in [("exbibyte", 1 << 60, U::STORAGE), ("misused", 16, U::MAP_READ | U::STORAGE)] {
            for mapped_at_creation in [false, true] {
                let desc = wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation };
                let e = vk.new_buffer(&desc).expect_err("the device cannot provide this buffer");
                assert!(format!("{e:#}").contains(label), "{e:#}");
                eprintln!("{e:#}");
            }
        }
        assert_eq!(vk.matmul(&[2.0], &[3.0], 1, 1, 1).expect("still usable"), [6.0]);
    }

    /// Work on a device that is gone ends with an error, not a panic or a wait
    /// without end.
    #[test]
    fn a_lost_device_is_an_error() {
        let Ok(vk) = VulkanContext::try_new() else { return };
        vk.device().destroy();
        for _ in 0..2 {
            let e = vk.matmul(&[2.0], &[3.0], 1, 1, 1).expect_err("the device is gone");
            eprintln!("{e:#}");
        }
    }

    /// Kernel-only timing (run with --ignored --nocapture): 200 dispatches
    /// of one matmul in one submit, so submit/readback cost is excluded.
    /// Shapes are Qwen3-4B's projections and lm_head.
    #[test]
    #[ignore]
    fn probe_kernel_bandwidth() {
        use wgpu::util::DeviceExt;
        let Ok(vk) = VulkanContext::try_new() else { return };
        eprintln!("adapter: {}", vk.info.name);
        let cpu = Device::Cpu;
        let shapes = [
            (GgmlDType::Q4K, 9728usize, 2560usize),
            (GgmlDType::Q4K, 4096, 2560),
            (GgmlDType::Q4K, 2560, 9728),
            (GgmlDType::Q6K, 2560, 9728),
            (GgmlDType::Q6K, 1024, 2560),
            (GgmlDType::Q6K, 151936, 2560),
        ];
        let ms: Vec<usize> = std::env::var("PROBE_M")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| vec![1, 2, 4, 8]);
        for (dt, n, k) in shapes {
            let w = Tensor::randn(0f32, 1.0, (n, k), &cpu).unwrap();
            let q = QTensor::quantize(&w, dt).unwrap();
            let fmt = VkWeightFormat::from_ggml(dt).unwrap();
            vk.clear_weights();
            vk.upload_weight("p", fmt, &q.data().unwrap(), n, k).unwrap();
            let rw = vk.resident_weight("p").unwrap();
            assert_eq!(rw.pieces.len(), 1, "this probe times single-piece weights");
            let dev = vk.device();
            for &m in &ms {
                let x = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&vec![0.5f32; m * k]),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let y = dev.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (m * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let params = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&imp::qparams(&rw.pieces[0], n, k, m, fmt)),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: vk.qbind_layout(),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: rw.pieces[0].buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: x.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: y.as_entire_binding() },
                    ],
                });
                let (pipe, (gx, gy, gz)) = vk.qmatmul_kernel(fmt, n, k, m);
                let run = |iters: usize| {
                    let mut enc = dev.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipe);
                        pass.set_bind_group(0, &bg, &[]);
                        for _ in 0..iters {
                            pass.dispatch_workgroups(gx, gy, gz);
                        }
                    }
                    vk.queue().submit(Some(enc.finish()));
                    let _ = dev.poll(wgpu::PollType::Wait);
                };
                run(5);
                let iters = 200;
                let t = std::time::Instant::now();
                run(iters);
                let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let bytes = fmt.row_bytes(k) * n;
                eprintln!("[{dt:?} {n}x{k}] m={m}: {us:8.1} us  {:6.1} GB/s", bytes as f64 / 1e3 / us);
            }
        }
    }
}
