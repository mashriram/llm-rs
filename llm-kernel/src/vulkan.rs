//! Portable Vulkan GPU compute kernels via `wgpu` (WGSL).
//!
//! Enables real GPU acceleration on AMD, Intel, Qualcomm/Adreno, and NVIDIA GPUs
//! without requiring CUDA or Metal. Compiled only with `--features vulkan`;
//! non-Vulkan builds compile a zero-cost stub.

use anyhow::Result;

/// Summary of a detected Vulkan GPU adapter.
#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub vendor: u32,
    pub backend: String,
}

#[cfg(feature = "vulkan")]
mod imp {
    use super::*;
    use anyhow::anyhow;
    use wgpu::util::DeviceExt;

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

    pub struct VulkanContext {
        pub info: VulkanDeviceInfo,
        device: wgpu::Device,
        queue: wgpu::Queue,
        matmul_pipeline: wgpu::ComputePipeline,
        rmsnorm_pipeline: wgpu::ComputePipeline,
        silu_pipeline: wgpu::ComputePipeline,
        softmax_pipeline: wgpu::ComputePipeline,
    }

    fn run_sync<F: std::future::Future>(fut: F) -> F::Output {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            tokio::task::block_in_place(|| handle.block_on(fut))
        } else {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("failed to create tokio runtime for Vulkan init");
            rt.block_on(fut)
        }
    }

    impl VulkanContext {
        /// Probe whether a real Vulkan GPU adapter is available on this machine.
        pub fn detect_adapter() -> Option<VulkanDeviceInfo> {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..Default::default()
            });
            let adapter = run_sync(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .ok()?;
            let info = adapter.get_info();
            Some(VulkanDeviceInfo {
                name: info.name,
                vendor: info.vendor,
                backend: format!("{:?}", info.backend),
            })
        }

        /// Initialize a Vulkan GPU compute context and compile all WGSL pipelines.
        pub fn try_new() -> Result<Self> {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..Default::default()
            });
            let adapter = run_sync(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .map_err(|e| anyhow!("No Vulkan GPU adapter found: {e:?}"))?;
            let adapter_info = adapter.get_info();
            let (device, queue) = run_sync(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("llm-rs-vulkan"),
                ..Default::default()
            }))
            .map_err(|e| anyhow!("Failed to create Vulkan device: {e}"))?;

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

            let matmul_pipeline = make_pipeline("matmul", MATMUL_WGSL);
            let rmsnorm_pipeline = make_pipeline("rmsnorm", RMSNORM_WGSL);
            let silu_pipeline = make_pipeline("silu", SILU_WGSL);
            let softmax_pipeline = make_pipeline("softmax", SOFTMAX_WGSL);

            Ok(Self {
                info: VulkanDeviceInfo {
                    name: adapter_info.name,
                    vendor: adapter_info.vendor,
                    backend: format!("{:?}", adapter_info.backend),
                },
                device,
                queue,
                matmul_pipeline,
                rmsnorm_pipeline,
                silu_pipeline,
                softmax_pipeline,
            })
        }

        fn readback_f32(&self, out_buf: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
            let byte_len = (count * std::mem::size_of::<f32>()) as u64;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(out_buf, 0, &staging, 0, byte_len);
            self.queue.submit(Some(enc.finish()));

            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = self.device.poll(wgpu::PollType::Wait);
            rx.recv()
                .map_err(|e| anyhow!("Vulkan readback channel error: {e}"))?
                .map_err(|e| anyhow!("Vulkan buffer map failed: {e:?}"))?;
            let data = slice.get_mapped_range();
            let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
            drop(data);
            staging.unmap();
            Ok(out)
        }

        /// Execute `C = A @ B` (`[m, k] @ [k, n] -> [m, n]`) on the Vulkan GPU.
        pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
            let dims = MatmulDims { m: m as u32, n: n as u32, k: k as u32, _pad: 0 };
            let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dims"),
                contents: bytemuck::bytes_of(&dims),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let a_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("a"),
                contents: bytemuck::cast_slice(a),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let b_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("b"),
                contents: bytemuck::cast_slice(b),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("c"),
                size: (m * n * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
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
            self.readback_f32(&c_buf, m * n)
        }

        /// Execute row-wise RMSNorm on `[rows, cols]` on the Vulkan GPU.
        pub fn rmsnorm(&self, x: &[f32], w: &[f32], rows: usize, cols: usize, eps: f32) -> Result<Vec<f32>> {
            let params = RmsParams { rows: rows as u32, cols: cols as u32, eps, _pad: 0 };
            let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let x_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let w_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w"),
                contents: bytemuck::cast_slice(w),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let y_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size: (rows * cols * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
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
            self.readback_f32(&y_buf, rows * cols)
        }

        /// Execute elementwise SiLU (`x * sigmoid(x)`) on the Vulkan GPU.
        pub fn silu(&self, x: &[f32]) -> Result<Vec<f32>> {
            let params = UnaryParams { a: x.len() as u32, b: 0, c: 0, d: 0 };
            let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let x_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let y_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size: (x.len() * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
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
            self.readback_f32(&y_buf, x.len())
        }

        /// Execute numerically-stable row softmax on `[rows, cols]` on the Vulkan GPU.
        pub fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
            let params = UnaryParams { a: rows as u32, b: cols as u32, c: 0, d: 0 };
            let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let x_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let y_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size: (rows * cols * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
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
            self.readback_f32(&y_buf, rows * cols)
        }
    }
}

#[cfg(not(feature = "vulkan"))]
mod imp {
    use super::*;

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
    }
}

pub use imp::VulkanContext;
