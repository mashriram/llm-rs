//! Device and compute-dtype selection for a model about to load, and the
//! device memory budget for weights.

use super::super::*;

impl CandleBackend {
    /// Picks the device for the model at `path` (hardware profile + size
    /// estimate), the compute dtype, and the device weight budget.
    pub(super) fn select_device(&mut self, path: &Path) -> Result<()> {
        // Estimate model size in bytes from files on disk
        let mut estimated_bytes = 0;
        if path.is_file() {
            estimated_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        } else if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() {
                        if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                            let ext_lower = ext.to_lowercase();
                            // Weight files only: IR sidecars (`*.ir.*`) and
                            // `mmproj` media projectors are not text weights.
                            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                            let sidecar = fname.contains(".ir.") || fname.starts_with("mmproj");
                            if ext_lower == "safetensors" && !sidecar {
                                // Text tensors only (header read); media towers load lazily.
                                estimated_bytes += crate::loader::safetensors::text_tensor_bytes(&p)
                                    .unwrap_or_else(|_| std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
                            } else if (ext_lower == "bin" || ext_lower == "gguf") && !sidecar {
                                estimated_bytes += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                            }
                        }
                    }
                }
            }
        }

        // Hardware-aware dynamic device selection via HardwareProfile.
        // `choose_device` deliberately returns `Err` when the model won't fit in
        // either VRAM or system RAM ("clean error > OS kill" — see its doc comment);
        // swallowing that with `unwrap_or(Cpu)` would defeat that safety mechanism
        // entirely, so we propagate it instead of guessing.
        let profile = crate::profile::HardwareProfile::get();
        // A tensor-parallel rank holds about 1/world of the weights.
        let world = self.tp.as_ref().map_or(1, |t| t.world_size().max(1)) as u64;
        let target_backend = profile.choose_device(estimated_bytes / world)
            .map_err(|e| anyhow!("Refusing to load model: {e}"))?;

        // Explicit, narrow opt-in escape hatch: if a GPU device fails to initialize
        // (driver/runtime issue, not a capacity issue — HardwareProfile already
        // decided the model fits), the default is a hard `Err` per CLAUDE.md's
        // "no silent fallback to a different backend" rule. Setting
        // LLM_ALLOW_CPU_FALLBACK=1 opts into the old silent-downgrade behavior,
        // loudly logged, for environments that would rather run slow than not run.
        let allow_cpu_fallback = crate::profile::env_flag("LLM_ALLOW_CPU_FALLBACK");
        if crate::profile::env_flag("LLM_FORCE_VULKAN") {
            self.vk_choice = VkChoice::Asked;
        }
        let target_backend = match target_backend {
            crate::profile::BackendChoice::Vulkan if self.vk_choice == VkChoice::Declined => crate::profile::BackendChoice::Cpu,
            other => other,
        };
        let dev = match target_backend {
            crate::profile::BackendChoice::Cuda => {
                match crate::backends::cuda_graph::open_cuda(self.cuda_device_id) {
                    Ok(d) => {
                        #[cfg(feature = "cuda")]
                        if let Device::Cuda(cd) = &d {
                            // SAFETY: CandleBackend executes all GPU ops on this single
                            // dedicated stream (serialized by the engine thread), so
                            // cross-stream event tracking is unnecessary and disabling it
                            // avoids event-capture restrictions for CUDA graphs.
                            unsafe { cd.disable_event_tracking(); }
                        }
                        d
                    }
                    Err(e) if allow_cpu_fallback => {
                        tracing::warn!(
                            "CUDA init failed ({e}); LLM_ALLOW_CPU_FALLBACK=1 set, falling back to CPU (SLOW)"
                        );
                        Device::Cpu
                    }
                    Err(e) => {
                        return Err(anyhow!(
                            "CUDA device init failed ({e}) and HardwareProfile selected CUDA \
                             for this model. Not silently falling back to CPU (set \
                             LLM_ALLOW_CPU_FALLBACK=1 to opt into that instead)."
                        ));
                    }
                }
            }
            crate::profile::BackendChoice::Metal => {
                match Device::new_metal(0) {
                    Ok(d) => d,
                    Err(e) if allow_cpu_fallback => {
                        tracing::warn!(
                            "Metal init failed ({e}); LLM_ALLOW_CPU_FALLBACK=1 set, falling back to CPU (SLOW)"
                        );
                        Device::Cpu
                    }
                    Err(e) => {
                        return Err(anyhow!(
                            "Metal device init failed ({e}) and HardwareProfile selected Metal \
                             for this model. Not silently falling back to CPU (set \
                             LLM_ALLOW_CPU_FALLBACK=1 to opt into that instead)."
                        ));
                    }
                }
            }
            crate::profile::BackendChoice::Vulkan => {
                if self.vulkan.is_none() {
                    let vk = std::sync::Arc::new(llm_kernel::VulkanContext::try_new()?);
                    println!(
                        "  [vulkan] executing compute kernels on '{}' ({})",
                        vk.info.name, vk.info.backend
                    );
                    self.vulkan = Some(vk);
                }
                Device::Cpu
            }
            crate::profile::BackendChoice::Cpu => Device::Cpu,
        };
        // Every candle GPU starts from the same fixed seed: each server start
        // would sample the same "random" tokens. (The host draws from a
        // generator the OS seeds, and greedy decoding draws nothing.) 32 bits:
        // Metal takes no more.
        if !dev.is_cpu() {
            dev.set_seed(u64::from(rand::random::<u32>()))?;
        }
        self.device = dev.clone();
        // Activation dtype: BF16 wherever the device computes BF16 correctly
        // (F32 exponent range - no F16 overflow - and no per-op casts around
        // BF16 GEMMs); F16 on accelerators without it; F32 on CPU. Norms and
        // softmax still accumulate in F32 internally.
        self.compute_dtype = if dev.is_cpu() {
            DType::F32
        } else if std::env::var("LLM_ACT_DTYPE").as_deref() == Ok("f16") {
            DType::F16
        } else if std::env::var("LLM_ACT_DTYPE").as_deref() == Ok("f32") {
            // To tell rounding from wrong math: slower, and no paged KV.
            DType::F32
        } else {
            match probe_bf16_matmul(&dev) {
                DType::BF16 => DType::BF16,
                _ => DType::F16,
            }
        };
        // Recurrent (SSM / DeltaNet) state storage: BF16 alongside BF16
        // activations (half the per-sequence state memory - vLLM does the
        // same); F32 otherwise. The recurrences always compute in F32.
        // LLM_SSM_STATE_DTYPE=f32 keeps full-precision storage.
        {
            let ssm_dt = if self.compute_dtype == DType::BF16
                && std::env::var("LLM_SSM_STATE_DTYPE").as_deref() != Ok("f32")
            {
                DType::BF16
            } else {
                DType::F32
            };
            let mut pool = crate::backends::ssm_pool::SsmStatePool::new();
            pool.set_dtype(ssm_dt)?;
            *self.ssm_pool.lock() = pool;
        }

        // Determine cache budget dynamically (leave 2.0 GB headroom for activations/KV cache)
        let vram_headroom_bytes: u64 = 2_000 * 1024 * 1024;
        let mut free_vram = profile.gpu_vram_free_bytes.unwrap_or(0);
        // The process-wide profile sees the most-free GPU; measure the one
        // actually selected (`--gpu-id`), through its own context.
        #[cfg(feature = "cuda")]
        if let Device::Cuda(cd) = &dev {
            if let Ok((free, _total)) = cd.cuda_stream().context().mem_get_info() {
                free_vram = free as u64;
            }
        }
        let mut measured = true;
        if free_vram == 0 && !dev.is_cpu() {
            // HardwareProfile could not measure free VRAM/unified memory. Rather than
            // guessing a generous 6-8 GB is available (which contradicts this project's
            // own HardwareProfile design of never guessing VRAM — see choose_device's
            // "clean error > OS kill" doc comment), fall back to a small, conservative
            // fixed budget and say so loudly. Worst case this under-utilizes VRAM;
            // it will never overcommit it.
            const CONSERVATIVE_UNMEASURED_VRAM_BYTES: u64 = 1_500 * 1024 * 1024; // 1.5 GB
            tracing::warn!(
                "Free VRAM/Unified Memory could not be measured for {:?}; using a conservative \
                 {:.1} GB budget instead of assuming several GB are free.",
                dev, CONSERVATIVE_UNMEASURED_VRAM_BYTES as f64 / 1e9
            );
            free_vram = CONSERVATIVE_UNMEASURED_VRAM_BYTES;
            measured = false;
        }
        // Tensor-parallel ranks on the same device split it: every rank
        // learns how many ranks share its device and the free memory they
        // measured before any of them allocated weights.
        self.device_share = 1;
        if let Some(tp) = self.tp.clone() {
            let (share, free) = device_share(tp.as_ref(), &dev, free_vram)?;
            if share > 1 {
                tracing::info!(
                    "tensor parallel: {share} ranks share this device; each budgets 1/{share} of {:.1} GB free",
                    free as f64 / 1e9
                );
                println!("  [tp] {share} ranks share this device: each budgets 1/{share} of its free memory");
            }
            self.device_share = share;
            free_vram = free;
        }
        let share = self.device_share as u64;
        // The fallback already is the weight budget; subtracting the headroom
        // from it would leave zero and push every weight to the host.
        self.gpu_cache_budget = if measured { free_vram.saturating_sub(vram_headroom_bytes) / share } else { free_vram / share };
        // Lower-only override, to exercise partial-offload placements
        // deterministically (tests, reproducing memory-pressure bugs).
        if let Some(gb) = std::env::var("LLM_WEIGHT_BUDGET_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
            self.gpu_cache_budget = self.gpu_cache_budget.min((gb * 1e9) as u64);
        }
        tracing::info!(
            "GPU cache budget: {:.1} GB (free VRAM/Unified Memory: {:.1} GB)",
            self.gpu_cache_budget as f64 / 1e9,
            free_vram as f64 / 1e9
        );

        Ok(())
    }
}

/// Identity of the physical device `dev` across processes: host name plus
/// the GPU's UUID (stable under `CUDA_VISIBLE_DEVICES` remapping). Devices
/// without a UUID fall back to the host and device kind/ordinal.
fn device_fingerprint(dev: &Device) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .unwrap_or_default()
        .trim()
        .hash(&mut h);
    match dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(cd) => match cd.cuda_stream().context().uuid() {
            Ok(u) => {
                "cuda".hash(&mut h);
                u.bytes.iter().map(|b| *b as u8).collect::<Vec<u8>>().hash(&mut h);
            }
            Err(_) => format!("{:?}", dev.location()).hash(&mut h),
        },
        _ => format!("{:?}", dev.location()).hash(&mut h),
    }
    h.finish()
}

/// How many ranks of `tp` (this one included) use the same physical device,
/// and the most free memory any of them measured on it. All ranks measure
/// before this exchange and nobody allocates weights until it completes, so
/// that is the device's free memory before any rank's weights.
fn device_share(tp: &dyn crate::tp::Collective, dev: &Device, free_bytes: u64) -> Result<(usize, u64)> {
    // Per rank: 48 bits of fingerprint as three 16-bit parts, and free MiB,
    // all exactly representable in f32 (a sum with zeros is exact).
    const SLOT: usize = 4;
    let (rank, world) = (tp.rank(), tp.world_size());
    let fp = device_fingerprint(dev) & 0xffff_ffff_ffff;
    let free_mib = (free_bytes >> 20).min((1 << 24) - 1);
    let mut buf = vec![0f32; world * SLOT];
    let mine = [(fp & 0xffff) as f32, ((fp >> 16) & 0xffff) as f32, ((fp >> 32) & 0xffff) as f32, free_mib as f32];
    buf[rank * SLOT..(rank + 1) * SLOT].copy_from_slice(&mine);
    tp.all_reduce_sum(&mut buf)?;
    let mut share = 0;
    let mut free = 0u64;
    for r in buf.chunks_exact(SLOT) {
        if r[..3] == mine[..3] {
            share += 1;
            free = free.max((r[3] as u64) << 20);
        }
    }
    if share == 0 {
        return Err(anyhow!("tensor parallel: device exchange lost this rank's own entry"));
    }
    Ok((share, free))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ranks on one device (threads, CPU) all count each other and agree on
    /// the largest free memory any of them measured.
    #[test]
    fn ranks_on_one_device_count_each_other() -> Result<()> {
        let group = crate::tp::LocalGroup::new(3);
        let handles: Vec<_> = (0..3u64)
            .map(|r| {
                let m = group.member(r as usize);
                std::thread::spawn(move || device_share(m.as_ref(), &Device::Cpu, (10 + r) << 30))
            })
            .collect();
        for h in handles {
            let (share, free) = h.join().map_err(|_| anyhow!("rank panicked"))??;
            assert_eq!((share, free), (3, 12 << 30));
        }
        Ok(())
    }
}
