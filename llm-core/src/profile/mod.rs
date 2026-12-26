//! Hardware profiling: detect available devices, memory budgets, and CPU capabilities.
//!
//! Provides:
//! - `HardwareProfile` — one-time detection of GPU/CPU memory and backend choice
//! - `CpuSimdCaps` — CPU SIMD feature detection for diagnostic logging
//!
//! # Usage
//! ```
//! use llm_core::profile::HardwareProfile;
//! let profile = HardwareProfile::get();
//! let model_bytes = 4_000_000_000;
//! let target = profile.choose_device(model_bytes);
//! ```

use std::process::Command;
use std::sync::OnceLock;
use tracing::{info, warn};
use sysinfo::System;

// ---------------------------------------------------------------------------
// BackendChoice
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    Cuda,
    Metal,
    Vulkan,
    Cpu,
}

// ---------------------------------------------------------------------------
// CpuSimdCaps — Phase 1.1
// ---------------------------------------------------------------------------

/// CPU SIMD capabilities detected at runtime.
///
/// Logged once at startup so bug reports can surface hardware context.
/// This does NOT add custom SIMD kernels — Candle uses these internally;
/// we surface them for observability only.
#[derive(Debug, Clone, Copy)]
pub struct CpuSimdCaps {
    pub avx2: bool,
    pub avx512f: bool,
    pub neon: bool,
}

impl CpuSimdCaps {
    pub fn detect() -> Self {
        Self {
            avx2: {
                #[cfg(target_arch = "x86_64")]
                { is_x86_feature_detected!("avx2") }
                #[cfg(not(target_arch = "x86_64"))]
                { false }
            },
            avx512f: {
                #[cfg(target_arch = "x86_64")]
                { is_x86_feature_detected!("avx512f") }
                #[cfg(not(target_arch = "x86_64"))]
                { false }
            },
            neon: cfg!(target_arch = "aarch64"),
        }
    }

    /// Log detected capabilities once at startup.
    pub fn log(&self) {
        info!(
            "CPU SIMD caps: AVX2={}, AVX-512F={}, NEON={}",
            self.avx2, self.avx512f, self.neon
        );
        if !self.avx2 && !self.neon {
            warn!(
                "No AVX2 or NEON detected. CPU inference will be significantly slower. \
                 Consider using a machine with AVX2 support."
            );
        }
    }
}

// ---------------------------------------------------------------------------
// HardwareProfile
// ---------------------------------------------------------------------------

/// Immutable hardware snapshot taken once at process startup.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub gpu_vram_total_bytes: Option<u64>,
    pub gpu_vram_free_bytes: Option<u64>,
    pub system_ram_total_bytes: u64,
    pub system_ram_free_bytes: u64,
    pub cpu_cores: usize,
    pub backend: BackendChoice,
    pub simd: CpuSimdCaps,
}

static PROFILE: OnceLock<HardwareProfile> = OnceLock::new();

impl HardwareProfile {
    /// Get or initialize the global hardware profile (detects once, then cached).
    pub fn get() -> &'static Self {
        PROFILE.get_or_init(Self::detect)
    }

    fn detect() -> Self {
        // Only memory and the CPU list: a full refresh also walks every process
        // of the machine, which takes longer than reading a small model.
        // A hardware-detection failure is a loud, clear error here
        // (no silent fallback to guessed values), not a panic-free default.
        let mut sys = System::new()
            .expect("sysinfo: failed to detect system hardware (RAM/CPU) - cannot proceed without basic hardware info");
        sys.refresh_memory();
        sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());

        let system_ram_total_bytes = sys.total_memory();
        // `free_memory()` (Linux's MemFree) excludes reclaimable page cache/
        // buffers, which can read as only a few hundred MB on a long-running
        // box with a warm cache even with tens of GB practically available -
        // a real, confirmed bug: it made the OOM guard below reject loads
        // that would have fit. `available_memory()` (Linux's MemAvailable)
        // is the kernel's own estimate of what a new allocation can actually
        // get, which is what this guard needs.
        let system_ram_free_bytes = sys.available_memory();
        let cpu_cores = sys.cpus().len();
        let simd = CpuSimdCaps::detect();
        simd.log();

        let mut gpu_vram_total_bytes = None;
        let mut gpu_vram_free_bytes = None;
        let mut backend = BackendChoice::Cpu;

        if candle_core::utils::cuda_is_available() {
            // Step 1: try nvidia-smi (most reliable, gives MiB precision).
            if let Some((total_mib, free_mib)) = query_nvidia_smi() {
                gpu_vram_total_bytes = Some(total_mib * 1024 * 1024);
                gpu_vram_free_bytes = Some(free_mib * 1024 * 1024);
                backend = BackendChoice::Cuda;
                info!("GPU: {} MiB VRAM total, {} MiB free (via nvidia-smi)", total_mib, free_mib);
            } else if let Some((total_bytes, free_bytes)) = query_cuda_driver() {
                gpu_vram_total_bytes = Some(total_bytes);
                gpu_vram_free_bytes = Some(free_bytes);
                backend = BackendChoice::Cuda;
                info!(
                    "GPU: {:.2} MiB VRAM total, {:.2} MiB free (via CUDA driver API)",
                    total_bytes as f64 / 1024.0 / 1024.0,
                    free_bytes as f64 / 1024.0 / 1024.0
                );
            } else {
                // Step 3: nvidia-smi and driver API both failed (e.g. no driver/libs).
                // Refuse to guess — fall back to CPU with a clear warning.
                // Guessing 8 GB on a 4 GB card or refusing to use a 24 GB card is equally wrong.
                warn!(
                    "CUDA is available but nvidia-smi query and CUDA driver API both failed. \
                     Cannot determine free VRAM safely. Falling back to CPU. Set LLM_FORCE_CUDA=1 to override (risk: OOM)."
                );
                if !matches!(std::env::var("LLM_FORCE_CUDA").as_deref(), Err(_) | Ok("") | Ok("0") | Ok("false")) {
                    // User explicitly opts in; assume conservative 4 GB.
                    gpu_vram_total_bytes = Some(4 * 1024 * 1024 * 1024);
                    gpu_vram_free_bytes = Some(3 * 1024 * 1024 * 1024);
                    backend = BackendChoice::Cuda;
                    warn!("LLM_FORCE_CUDA set — assuming 4 GB VRAM. OOM risk if model is larger.");
                }
            }
        } else if let Some((total, free)) = query_metal_vram() {
            gpu_vram_total_bytes = Some(total);
            gpu_vram_free_bytes = Some(free);
            backend = BackendChoice::Metal;
            info!(
                "GPU: {:.2} MiB Metal Unified Memory limit, {:.2} MiB recommended free (via Metal API)",
                total as f64 / 1024.0 / 1024.0,
                free as f64 / 1024.0 / 1024.0
            );
        } else if let Some(vk) = llm_kernel::VulkanContext::detect_adapter().filter(|vk| !vk.software) {
            backend = BackendChoice::Vulkan;
            info!("GPU: {} ({}, vendor 0x{:04x}) via Vulkan/WGSL", vk.name, vk.backend, vk.vendor);
        } else {
            info!("Running on CPU.");
        }

        Self {
            gpu_vram_total_bytes,
            gpu_vram_free_bytes,
            system_ram_total_bytes,
            system_ram_free_bytes,
            cpu_cores,
            backend,
            simd,
        }
    }

    /// Choose where to run a model of the given estimated byte size.
    ///
    /// Applies a **15% safety headroom** to account for KV-cache growth during
    /// long sequences. On CUDA, checks free VRAM. On CPU, checks free RAM and
    /// refuses to load if the model would OOM (clean error > OS kill).
    pub fn choose_device(&self, estimated_bytes: u64) -> Result<BackendChoice, String> {
        if !matches!(std::env::var("LLM_FORCE_CPU").as_deref(), Err(_) | Ok("") | Ok("0") | Ok("false")) {
            info!("LLM_FORCE_CPU is set → forcing CPU execution.");
            return Ok(BackendChoice::Cpu);
        }

        if !matches!(std::env::var("LLM_FORCE_VULKAN").as_deref(), Err(_) | Ok("") | Ok("0") | Ok("false")) {
            if let Some(vk) = llm_kernel::VulkanContext::detect_adapter() {
                info!("LLM_FORCE_VULKAN is set → forcing Vulkan GPU ({}).", vk.name);
                return Ok(BackendChoice::Vulkan);
            }
            warn!("LLM_FORCE_VULKAN is set but no Vulkan adapter was detected (was llm-rs built with --features vulkan?).");
        }

        // 15% headroom for KV cache growth and fragmentation.
        let required = (estimated_bytes as f64 * 1.15) as u64;

        let force_cuda = !matches!(
            std::env::var("LLM_FORCE_CUDA").as_deref(),
            Err(_) | Ok("") | Ok("0") | Ok("false")
        );

        if self.backend == BackendChoice::Cuda || self.backend == BackendChoice::Metal {
            if let Some(free_bytes) = self.gpu_vram_free_bytes {
                if required < free_bytes || (force_cuda && self.backend == BackendChoice::Cuda) {
                    if required >= free_bytes {
                        warn!(
                            "Model: {:.2} MB (with 15% headroom: {:.2} MB) exceeds free VRAM ({:.2} MB), \
                             but LLM_FORCE_CUDA is set → using hybrid GPU + host layer streaming.",
                            mb(estimated_bytes), mb(required), mb(free_bytes)
                        );
                    } else {
                        info!(
                            "Model: {:.2} MB (with 15% headroom: {:.2} MB). Free VRAM/Unified Memory: {:.2} MB. → {:?}.",
                            mb(estimated_bytes), mb(required), mb(free_bytes), self.backend
                        );
                    }
                    return Ok(self.backend);
                }
                // Larger than VRAM: still run on the accelerator and keep the
                // overflow in host RAM (weight placement fills VRAM first, in
                // execution order) - partial offload beats CPU-only. Only when
                // host RAM can't hold the overflow either do we fall through.
                // Apple Silicon's GPU memory IS host RAM: there is no separate
                // pool to spill into, so a model that overflows it can't be
                // partially offloaded.
                let separate_host_pool = self.backend != BackendChoice::Metal;
                if separate_host_pool
                    && required.saturating_sub(free_bytes) < self.system_ram_free_bytes
                    && !matches!(std::env::var("LLM_NO_OFFLOAD").as_deref(), Ok("1") | Ok("true"))
                {
                    warn!(
                        "Model: {:.2} MB (with 15% headroom: {:.2} MB) exceeds free VRAM ({:.2} MB) → {:?} with \
                         the overflow in host RAM (set LLM_NO_OFFLOAD=1 for CPU-only).",
                        mb(estimated_bytes), mb(required), mb(free_bytes), self.backend
                    );
                    return Ok(self.backend);
                }
                warn!(
                    "Model: {:.2} MB (with 15% headroom: {:.2} MB) exceeds VRAM/Unified Memory: {:.2} MB. → CPU.",
                    mb(estimated_bytes), mb(required), mb(free_bytes)
                );
            }
        }

        // CPU path: guard against RAM OOM.
        if required >= self.system_ram_free_bytes {
            return Err(format!(
                "Model requires {:.2} MB (with 15% headroom) but only {:.2} MB RAM is free. \
                 Aborting to prevent OOM. Free up memory or use a smaller/quantized model.",
                mb(required), mb(self.system_ram_free_bytes)
            ));
        }

        if self.backend == BackendChoice::Vulkan {
            return Ok(BackendChoice::Vulkan);
        }

        Ok(BackendChoice::Cpu)
    }

    /// Resolve a `candle_core::Device` using the hardware-aware memory budget
    /// across CUDA, Metal (Apple Silicon), and CPU (x86 AVX2/AVX-512, ARM64 NEON).
    pub fn choose_candle_device(&self, estimated_bytes: u64) -> Result<candle_core::Device, String> {
        match self.choose_device(estimated_bytes)? {
            BackendChoice::Cuda => crate::backends::cuda_graph::open_cuda(0)
                .map_err(|e| format!("CUDA device 0 init failed: {e}")),
            BackendChoice::Metal => candle_core::Device::new_metal(0)
                .map_err(|e| format!("Metal device 0 init failed: {e}")),
            BackendChoice::Vulkan | BackendChoice::Cpu => Ok(candle_core::Device::Cpu),
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Whether an environment variable switches something on: it is set, and not
/// to nothing, `0` or `false`.
pub fn env_flag(name: &str) -> bool {
    !matches!(std::env::var(name).as_deref(), Err(std::env::VarError::NotPresent) | Ok("") | Ok("0") | Ok("false"))
}

/// Query nvidia-smi for (total_MiB, free_MiB). Returns None on any failure.
pub fn query_nvidia_smi() -> Option<(u64, u64)> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut best: Option<(u64, u64)> = None;
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() == 2 {
            if let (Ok(total), Ok(free)) = (parts[0].parse::<u64>(), parts[1].parse::<u64>()) {
                if best.map(|(_, best_free)| free > best_free).unwrap_or(true) {
                    best = Some((total, free));
                }
            }
        }
    }
    best
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / 1024.0 / 1024.0
}

#[cfg(feature = "cuda")]
fn query_cuda_driver() -> Option<(u64, u64)> {
    use candle_core::cuda_backend::cudarc::driver::result::mem_get_info;
    if let Ok((free, total)) = mem_get_info() {
        Some((total as u64, free as u64))
    } else {
        None
    }
}

#[cfg(not(feature = "cuda"))]
fn query_cuda_driver() -> Option<(u64, u64)> {
    None
}

/// Free memory on `device` right now, if it can be measured: CUDA (driver,
/// on the device's own context), Metal (recommended working set minus what
/// is allocated - unified memory), CPU (Linux `MemAvailable`).
pub fn device_free_bytes(device: &candle_core::Device) -> Option<u64> {
    match device {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(cd) => {
            use candle_core::cuda_backend::cudarc::driver::result::mem_get_info;
            cd.cuda_stream().context().bind_to_thread().ok()?;
            mem_get_info().ok().map(|(free, _)| free as u64)
        }
        candle_core::Device::Cpu => linux_mem_available(),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        candle_core::Device::Metal(_) => query_metal_vram().map(|(_, free)| free),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

fn linux_mem_available() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn query_metal_vram() -> Option<(u64, u64)> {
    if candle_core::Device::new_metal(0).is_ok() {
        if let Some(dev) = metal::Device::system_default() {
            let recommended = dev.recommended_max_working_set_size();
            let current_allocated = dev.current_allocated_size();
            let free = recommended.saturating_sub(current_allocated);
            Some((recommended, free))
        } else {
            None
        }
    } else {
        None
    }
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn query_metal_vram() -> Option<(u64, u64)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_switches_an_option_off() {
        for (value, on) in [("1", true), ("true", true), ("0", false), ("false", false), ("", false)] {
            std::env::set_var("LLM_TEST_ENV_FLAG", value);
            assert_eq!(env_flag("LLM_TEST_ENV_FLAG"), on, "{value:?}");
        }
        std::env::remove_var("LLM_TEST_ENV_FLAG");
        assert!(!env_flag("LLM_TEST_ENV_FLAG"));
    }

    const GB: u64 = 1 << 30;

    fn profile(backend: BackendChoice, vram_free: u64, ram_free: u64) -> HardwareProfile {
        HardwareProfile {
            gpu_vram_total_bytes: Some(vram_free),
            gpu_vram_free_bytes: Some(vram_free),
            system_ram_total_bytes: ram_free,
            system_ram_free_bytes: ram_free,
            cpu_cores: 8,
            backend,
            simd: CpuSimdCaps::detect(),
        }
    }

    #[test]
    fn discrete_gpu_offloads_overflow_to_host_ram() {
        let p = profile(BackendChoice::Cuda, 8 * GB, 64 * GB);
        assert_eq!(p.choose_device(10 * GB), Ok(BackendChoice::Cuda));
    }

    #[test]
    fn unified_memory_is_not_counted_twice() {
        // Metal's "VRAM" is the same RAM: 10 GB does not fit 8 GB free by
        // spilling into the (same) 64 GB, so the accelerator is not chosen.
        let p = profile(BackendChoice::Metal, 8 * GB, 64 * GB);
        assert_ne!(p.choose_device(10 * GB), Ok(BackendChoice::Metal));
        assert_eq!(p.choose_device(4 * GB), Ok(BackendChoice::Metal));
    }
}
