//! The device executor: buffers, pipelines, cached bind groups, and the
//! one-submit step.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anyhow::{anyhow, Result};

use super::super::imp::{qparams, VulkanContext, WeightPiece};
use crate::vulkan_quant::VkWeightFormat;
use super::plan::{assign_slots, SlotPlan};
use super::{shaders, DeviceOp, GateKind, ProgramSpec, Rows, StepInput};

/// Bytes between per-dispatch uniform blocks (>= every device's alignment).
const PARAM_STRIDE: u64 = 256;
/// Bytes of one uniform block (16 words).
const PARAM_BYTES: u64 = 64;
const MAX_GROUPS: u32 = 65535;
const MAX_HEAD_DIM: usize = 256;

struct Pipelines {
    rmsnorm: wgpu::ComputePipeline,
    add_rmsnorm: wgpu::ComputePipeline,
    bias: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    kv_write: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    gated: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let make = |label: &str, src: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            rmsnorm: make("vk_rmsnorm", shaders::RMSNORM),
            add_rmsnorm: make("vk_add_rmsnorm", shaders::ADD_RMSNORM),
            bias: make("vk_bias", shaders::BIAS),
            rope: make("vk_rope", shaders::ROPE),
            kv_write: make("vk_kv_write", shaders::KV_WRITE),
            attention: make("vk_attention", shaders::ATTENTION),
            gated: make("vk_gated", shaders::GATED),
            gather: make("vk_gather_last", shaders::GATHER_LAST),
        }
    }
}

/// One kernel launch of the step. Value ids are resolved to slot buffers
/// when bind groups are built.
enum Dispatch {
    RmsNorm { x: usize, w: String, out: usize, eps: f32, group: usize },
    AddRmsNorm { a: usize, b: usize, w: String, sum: usize, out: usize, eps: f32, group: usize },
    /// One piece of a weight with `stride` output features in all.
    MatMul { x: usize, w: WeightPiece, fmt: VkWeightFormat, stride: usize, k: usize, out: usize },
    Bias { bias: String, y: usize },
    Rope { x: usize, out: usize, head_dim: usize, half: usize, neox: bool, table: usize },
    KvWrite { k: usize, v: usize, layer: usize },
    Attention { q: usize, out: usize, layer: usize, nh: usize, nkv: usize, hd: usize, scale: f32, window: usize, softcap: f32 },
    Gated { g: usize, u: usize, out: usize, act: GateKind },
    Gather { x: usize, out: usize },
}

/// Paged K/V buffers of one layer (`words` u32 per token = n_kv * head_dim / 2).
struct KvLayer {
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    words: usize,
}

/// Per-step sizes and `meta`/`trig` layout.
struct StepDims {
    t: usize,
    s: usize,
    mb: usize,
    off_pos: usize,
    off_seq: usize,
    off_last: usize,
    off_tab: usize,
    /// Start of each RoPE table's rows in `trig`.
    trig_off: Vec<usize>,
}

pub(super) struct Program {
    vk: Arc<VulkanContext>,
    spec: ProgramSpec,
    plan: SlotPlan,
    pipes: Pipelines,
    dispatches: Vec<Dispatch>,
    vectors: HashMap<String, wgpu::Buffer>,
    /// (n_kv, head_dim) of each KV layer.
    kv_shapes: BTreeMap<usize, (usize, usize)>,
    kv: BTreeMap<usize, KvLayer>,
    kv_pages: usize,
    slots: Vec<wgpu::Buffer>,
    cap_t: usize,
    cap_s: usize,
    meta: Option<(wgpu::Buffer, usize)>,
    trig: Option<(wgpu::Buffer, usize)>,
    params: wgpu::Buffer,
    staging: Option<(wgpu::Buffer, u64)>,
    /// Built against the current buffers; cleared whenever one is reallocated.
    bind_groups: Vec<wgpu::BindGroup>,
}

impl Program {
    pub(super) fn new(vk: Arc<VulkanContext>, spec: ProgramSpec) -> Result<Self> {
        let dispatches = lower(&vk, &spec)?;
        let io: Vec<_> = spec.ops.iter().map(DeviceOp::io).collect();
        let plan = assign_slots(&spec.values, &io, spec.input, spec.output)?;
        if spec.values[spec.output].rows != Rows::Seqs {
            return Err(anyhow!("device program output must have one row per sequence"));
        }
        if spec.block_size == 0 {
            return Err(anyhow!("device program: KV block size is 0"));
        }
        let vectors = spec
            .vectors
            .iter()
            .map(|(name, v)| Ok((name.clone(), vk.buffer_of(name, bytemuck::cast_slice(v), wgpu::BufferUsages::STORAGE)?)))
            .collect::<Result<_>>()?;
        let mut kv_shapes = BTreeMap::new();
        for op in &spec.ops {
            if let DeviceOp::Attention { kv_layer, n_kv_heads, head_dim, .. } = op {
                if let Some(prev) = kv_shapes.insert(*kv_layer, (*n_kv_heads, *head_dim)) {
                    if prev != (*n_kv_heads, *head_dim) {
                        return Err(anyhow!("KV layer {kv_layer} used with two different shapes"));
                    }
                }
            }
        }
        let params = vk.new_buffer(&wgpu::BufferDescriptor {
            label: Some("vk_step_params"),
            size: (dispatches.len().max(1) as u64) * PARAM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })?;
        Ok(Self {
            pipes: vk.checked(|| Ok(Pipelines::new(vk.device())))?,
            vk,
            spec,
            plan,
            dispatches,
            vectors,
            kv_shapes,
            kv: BTreeMap::new(),
            kv_pages: 0,
            slots: Vec::new(),
            cap_t: 0,
            cap_s: 0,
            meta: None,
            trig: None,
            params,
            staging: None,
            bind_groups: Vec::new(),
        })
    }

    pub(super) fn device_bytes(&self) -> u64 {
        let slots: u64 = self.slots.iter().map(|b| b.size()).sum();
        let kv: u64 = self.kv.values().map(|l| l.k.size() + l.v.size()).sum();
        slots + kv
    }

    pub(super) fn run(&mut self, step: &StepInput<'_>) -> Result<Vec<f32>> {
        let dims = self.check_step(step)?;
        let max_page = step.block_tables.iter().flatten().copied().max().unwrap_or(0) as usize;
        self.ensure_capacity(&dims, max_page + 1)?;
        let vk = self.vk.clone();
        let out = vk.checked(|| self.launch(step, &dims));
        if out.is_err() {
            // They may be what the device refused.
            self.bind_groups.clear();
        }
        out
    }

    /// Records and runs the step; the buffers fit it.
    fn launch(&mut self, step: &StepInput<'_>, dims: &StepDims) -> Result<Vec<f32>> {
        self.upload_step(step, dims)?;
        let mut enc = self.vk.device().create_command_encoder(&Default::default());
        if self.bind_groups.is_empty() {
            self.bind_groups = self.build_bind_groups()?;
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (d, bg) in self.dispatches.iter().zip(&self.bind_groups) {
                let (pipe, (gx, gy, gz)) = self.kernel(d, dims);
                if gx == 0 || gy == 0 || gz == 0 {
                    continue;
                }
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(gx, gy, gz);
            }
        }
        let out_bytes = (dims.s * self.spec.values[self.spec.output].width * 4) as u64;
        let (staging, _) = self.staging.as_ref().ok_or_else(|| anyhow!("staging buffer missing"))?;
        let out_slot = &self.slots[self.plan.slot_of[self.spec.output]];
        enc.copy_buffer_to_buffer(out_slot, 0, staging, 0, out_bytes);
        self.vk.queue().submit(Some(enc.finish()));

        let slice = staging.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.vk.device().poll(wgpu::PollType::Wait);
        rx.recv()
            .map_err(|e| anyhow!("Vulkan readback channel error: {e}"))?
            .map_err(|e| anyhow!("Vulkan buffer map failed: {e:?}"))?;
        let out = bytemuck::cast_slice::<u8, f32>(&slice.get_mapped_range()).to_vec();
        staging.unmap();
        Ok(out)
    }

    /// Validates the step against the program and lays out `meta`/`trig`.
    fn check_step(&self, step: &StepInput<'_>) -> Result<StepDims> {
        let t = step.positions.len();
        let s = step.last_token.len();
        let in_w = self.spec.values[self.spec.input].width;
        if t == 0 || s == 0 {
            return Err(anyhow!("device step: empty batch"));
        }
        if t > MAX_GROUPS as usize {
            return Err(anyhow!("device step: {t} tokens exceed the {MAX_GROUPS}-token step limit"));
        }
        if step.token_seq.len() != t || step.input.len() != t * in_w || step.block_tables.len() != s {
            return Err(anyhow!(
                "device step: {t} positions, {} token->seq, {} input values (want {}), {} block tables for {s} sequences",
                step.token_seq.len(),
                step.input.len(),
                t * in_w,
                step.block_tables.len()
            ));
        }
        if step.last_token.iter().any(|&i| i as usize >= t) {
            return Err(anyhow!("device step: a last-token index is out of range"));
        }
        let bs = self.spec.block_size;
        for (i, (&pos, &seq)) in step.positions.iter().zip(step.token_seq).enumerate() {
            let table = step.block_tables.get(seq as usize).ok_or_else(|| anyhow!("token {i}: sequence {seq} out of range"))?;
            if pos as usize / bs >= table.len() {
                return Err(anyhow!("token {i} at position {pos} has no KV page (table of {} pages)", table.len()));
            }
        }
        let mb = step.block_tables.iter().map(Vec::len).max().unwrap_or(0);
        let mut trig_off = Vec::with_capacity(self.spec.rope_tables.len());
        let mut acc = 0usize;
        for table in &self.spec.rope_tables {
            trig_off.push(acc);
            acc += t * 2 * table.len();
        }
        Ok(StepDims { t, s, mb, off_pos: 0, off_seq: t, off_last: 2 * t, off_tab: 2 * t + s, trig_off })
    }

    /// Grows activation, metadata, readback and KV buffers to fit the step.
    fn ensure_capacity(&mut self, d: &StepDims, pages: usize) -> Result<()> {
        let vk = self.vk.clone();
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let limit = self.vk.max_binding();
        let mk = |label: &str, size: u64, usage| -> Result<wgpu::Buffer> {
            if size > limit {
                return Err(anyhow!("device program: {label} needs {size} bytes, over the device's {limit}-byte binding limit"));
            }
            vk.new_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false })
        };

        if d.t > self.cap_t || d.s > self.cap_s || self.slots.is_empty() {
            let (ct, cs) = (d.t.max(self.cap_t).next_power_of_two().max(16), d.s.max(self.cap_s).next_power_of_two().max(4));
            let mut slots = Vec::with_capacity(self.plan.slot_widths.len());
            for &(tw, sw) in &self.plan.slot_widths {
                slots.push(mk("vk_activation", (4 * (ct * tw).max(cs * sw)) as u64, storage)?);
            }
            self.slots = slots;
            (self.cap_t, self.cap_s) = (ct, cs);
            self.bind_groups.clear();
        }

        let meta_words = 2 * d.t + d.s + d.s * d.mb;
        if self.meta.as_ref().is_none_or(|(_, cap)| *cap < meta_words) {
            let cap = meta_words.next_power_of_two().max(64);
            self.meta = Some((mk("vk_step_meta", (cap * 4) as u64, storage)?, cap));
            self.bind_groups.clear();
        }
        let trig_words: usize = self.spec.rope_tables.iter().map(|t| d.t * 2 * t.len()).sum::<usize>().max(1);
        if self.trig.as_ref().is_none_or(|(_, cap)| *cap < trig_words) {
            let cap = trig_words.next_power_of_two().max(64);
            self.trig = Some((mk("vk_rope_trig", (cap * 4) as u64, storage)?, cap));
            self.bind_groups.clear();
        }
        let out_bytes = (self.cap_s * self.spec.values[self.spec.output].width * 4) as u64;
        if self.staging.as_ref().is_none_or(|(_, cap)| *cap < out_bytes) {
            let buf = vk.new_buffer(&wgpu::BufferDescriptor {
                label: Some("vk_logits_staging"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })?;
            self.staging = Some((buf, out_bytes));
        }

        if pages > self.kv_pages {
            // Doubling; existing pages are copied once per growth. The copy is
            // submitted here, not with the step: a step that fails later must
            // not leave the other sequences with empty pages.
            let bs = self.spec.block_size;
            // Doubling stops at what the device can bind, so that rounding up
            // never refuses pages that fit.
            let words = self.kv_shapes.values().map(|(nkv, hd)| nkv * hd / 2).max().unwrap_or(1);
            let fit = usize::try_from(limit / (bs * words * 4).max(1) as u64).unwrap_or(usize::MAX);
            let cap = pages.next_power_of_two().max(64).min(fit).max(pages);
            let mut grown = BTreeMap::new();
            for (&layer, &(nkv, hd)) in &self.kv_shapes {
                let words = nkv * hd / 2;
                let bytes = (cap * bs * words * 4) as u64;
                grown.insert(layer, KvLayer { k: mk("vk_kv_k", bytes, storage)?, v: mk("vk_kv_v", bytes, storage)?, words });
            }
            vk.checked(|| {
                let mut enc = vk.device().create_command_encoder(&Default::default());
                for (layer, old) in &self.kv {
                    if let Some(new) = grown.get(layer) {
                        enc.copy_buffer_to_buffer(&old.k, 0, &new.k, 0, old.k.size());
                        enc.copy_buffer_to_buffer(&old.v, 0, &new.v, 0, old.v.size());
                    }
                }
                vk.queue().submit(Some(enc.finish()));
                Ok(())
            })?;
            self.kv = grown;
            self.kv_pages = cap;
            self.bind_groups.clear();
        }
        Ok(())
    }

    /// Writes the step's input rows, metadata, RoPE tables and uniforms.
    fn upload_step(&self, step: &StepInput<'_>, d: &StepDims) -> Result<()> {
        let queue = self.vk.queue();
        let input_slot = &self.slots[self.plan.slot_of[self.spec.input]];
        queue.write_buffer(input_slot, 0, bytemuck::cast_slice(step.input));

        let mut meta: Vec<u32> = Vec::with_capacity(2 * d.t + d.s + d.s * d.mb);
        meta.extend_from_slice(step.positions);
        meta.extend_from_slice(step.token_seq);
        meta.extend_from_slice(step.last_token);
        for table in step.block_tables {
            meta.extend_from_slice(table);
            meta.extend(std::iter::repeat_n(0, d.mb - table.len()));
        }
        let (meta_buf, _) = self.meta.as_ref().ok_or_else(|| anyhow!("meta buffer missing"))?;
        queue.write_buffer(meta_buf, 0, bytemuck::cast_slice(&meta));

        if !self.spec.rope_tables.is_empty() {
            // Same arithmetic as the host path: angle = f32(pos) * inv_freq.
            let mut trig: Vec<f32> = Vec::new();
            for inv in &self.spec.rope_tables {
                for &pos in step.positions {
                    let p = pos as f32;
                    trig.extend(inv.iter().map(|&f| (p * f).cos()));
                    trig.extend(inv.iter().map(|&f| (p * f).sin()));
                }
            }
            let (trig_buf, _) = self.trig.as_ref().ok_or_else(|| anyhow!("trig buffer missing"))?;
            queue.write_buffer(trig_buf, 0, bytemuck::cast_slice(&trig));
        }

        let mut params = vec![0u8; self.dispatches.len() * PARAM_STRIDE as usize];
        for (i, disp) in self.dispatches.iter().enumerate() {
            let words = self.params(disp, d);
            let o = i * PARAM_STRIDE as usize;
            params[o..o + PARAM_BYTES as usize].copy_from_slice(bytemuck::cast_slice(&words));
        }
        queue.write_buffer(&self.params, 0, &params);
        Ok(())
    }

    fn rows(&self, v: usize, d: &StepDims) -> usize {
        match self.spec.values[v].rows {
            Rows::Tokens => d.t,
            Rows::Seqs => d.s,
        }
    }

    fn width(&self, v: usize) -> usize {
        self.spec.values[v].width
    }

    /// Uniform words of one dispatch (field order of the shader's `P`).
    fn params(&self, disp: &Dispatch, d: &StepDims) -> [u32; 16] {
        let mut w = [0u32; 16];
        let mut put = |vals: &[u32]| w[..vals.len()].copy_from_slice(vals);
        let u = |x: usize| x as u32;
        match disp {
            Dispatch::RmsNorm { x, eps, group, .. } => {
                put(&[u(self.rows(*x, d) * self.width(*x) / group), u(*group), eps.to_bits()])
            }
            Dispatch::AddRmsNorm { a, eps, group, .. } => {
                put(&[u(self.rows(*a, d) * self.width(*a) / group), u(*group), eps.to_bits()])
            }
            Dispatch::MatMul { x, w, fmt, stride, k, .. } => put(&qparams(w, *stride, *k, self.rows(*x, d), *fmt)),
            Dispatch::Bias { y, .. } => put(&[u(self.rows(*y, d) * self.width(*y)), u(self.width(*y))]),
            Dispatch::Rope { x, head_dim, half, neox, table, .. } => {
                let heads = self.width(*x) / head_dim;
                put(&[u(self.rows(*x, d) * heads), u(heads), u(*head_dim), u(*half), u(*neox as usize), u(d.trig_off[*table])])
            }
            Dispatch::KvWrite { k, layer, .. } => {
                let words = self.kv.get(layer).map_or(0, |l| l.words);
                put(&[u(self.rows(*k, d)), u(words), u(self.spec.block_size), u(d.mb), u(d.off_pos), u(d.off_seq), u(d.off_tab)])
            }
            Dispatch::Attention { q, nh, nkv, hd, scale, window, softcap, .. } => put(&[
                u(self.rows(*q, d)),
                u(*nh),
                u(*nkv),
                u(*hd),
                scale.to_bits(),
                u(*window),
                u(self.spec.block_size),
                u(d.mb),
                u(d.off_pos),
                u(d.off_seq),
                u(d.off_tab),
                softcap.to_bits(),
            ]),
            Dispatch::Gated { g, act, .. } => {
                let act = match act {
                    GateKind::Silu => 0,
                    GateKind::GeluTanh => 1,
                    GateKind::Relu2 => 2,
                };
                put(&[u(self.rows(*g, d) * self.width(*g)), act])
            }
            Dispatch::Gather { x, .. } => put(&[u(d.s * self.width(*x)), u(self.width(*x)), u(d.off_last)]),
        }
        w
    }

    /// Pipeline and workgroup grid of one dispatch for this step.
    fn kernel(&self, disp: &Dispatch, d: &StepDims) -> (wgpu::ComputePipeline, (u32, u32, u32)) {
        let rows_grid = |n: usize| -> (u32, u32, u32) {
            let n = n as u32;
            let gx = n.min(MAX_GROUPS);
            (gx, n.div_ceil(gx.max(1)), 1)
        };
        let elems_grid = |n: usize| rows_grid(n.div_ceil(256));
        let p = &self.pipes;
        match disp {
            Dispatch::RmsNorm { x, group, .. } => (p.rmsnorm.clone(), rows_grid(self.rows(*x, d) * self.width(*x) / group)),
            Dispatch::AddRmsNorm { a, group, .. } => (p.add_rmsnorm.clone(), rows_grid(self.rows(*a, d) * self.width(*a) / group)),
            Dispatch::MatMul { x, w, fmt, k, .. } => self.vk.qmatmul_kernel(*fmt, w.n, *k, self.rows(*x, d)),
            Dispatch::Bias { y, .. } => (p.bias.clone(), elems_grid(self.rows(*y, d) * self.width(*y))),
            Dispatch::Rope { x, head_dim, .. } => {
                (p.rope.clone(), elems_grid(self.rows(*x, d) * self.width(*x) / head_dim * (head_dim / 2)))
            }
            Dispatch::KvWrite { k, .. } => (p.kv_write.clone(), elems_grid(self.rows(*k, d) * self.width(*k) / 2)),
            Dispatch::Attention { q, nh, .. } => (p.attention.clone(), (*nh as u32, self.rows(*q, d) as u32, 1)),
            Dispatch::Gated { g, .. } => (p.gated.clone(), elems_grid(self.rows(*g, d) * self.width(*g))),
            Dispatch::Gather { x, .. } => (p.gather.clone(), elems_grid(d.s * self.width(*x))),
        }
    }

    fn build_bind_groups(&self) -> Result<Vec<wgpu::BindGroup>> {
        let device = self.vk.device();
        let slot = |v: usize| self.slots[self.plan.slot_of[v]].as_entire_binding();
        let vector = |name: &str| -> Result<wgpu::BindingResource<'_>> {
            Ok(self.vectors.get(name).ok_or_else(|| anyhow!("vector {name} missing"))?.as_entire_binding())
        };
        let kv = |layer: usize| self.kv.get(&layer).ok_or_else(|| anyhow!("KV layer {layer} missing"));
        let meta = || -> Result<wgpu::BindingResource<'_>> {
            Ok(self.meta.as_ref().ok_or_else(|| anyhow!("meta buffer missing"))?.0.as_entire_binding())
        };
        let mut out = Vec::with_capacity(self.dispatches.len());
        for (i, disp) in self.dispatches.iter().enumerate() {
            let params = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.params,
                offset: i as u64 * PARAM_STRIDE,
                size: wgpu::BufferSize::new(PARAM_BYTES),
            });
            let (layout, resources): (wgpu::BindGroupLayout, Vec<wgpu::BindingResource<'_>>) = match disp {
                Dispatch::RmsNorm { x, w, out, .. } => {
                    (self.pipes.rmsnorm.get_bind_group_layout(0), vec![params, slot(*x), vector(w)?, slot(*out)])
                }
                Dispatch::AddRmsNorm { a, b, w, sum, out, .. } => (
                    self.pipes.add_rmsnorm.get_bind_group_layout(0),
                    vec![params, slot(*a), slot(*b), vector(w)?, slot(*sum), slot(*out)],
                ),
                Dispatch::MatMul { x, w, out, .. } => {
                    (self.vk.qbind_layout().clone(), vec![params, w.buf.as_entire_binding(), slot(*x), slot(*out)])
                }
                Dispatch::Bias { bias, y } => (self.pipes.bias.get_bind_group_layout(0), vec![params, vector(bias)?, slot(*y)]),
                Dispatch::Rope { x, out, .. } => {
                    let trig = self.trig.as_ref().ok_or_else(|| anyhow!("trig buffer missing"))?.0.as_entire_binding();
                    (self.pipes.rope.get_bind_group_layout(0), vec![params, trig, slot(*x), slot(*out)])
                }
                Dispatch::KvWrite { k, v, layer } => {
                    let l = kv(*layer)?;
                    (
                        self.pipes.kv_write.get_bind_group_layout(0),
                        vec![params, meta()?, slot(*k), slot(*v), l.k.as_entire_binding(), l.v.as_entire_binding()],
                    )
                }
                Dispatch::Attention { q, out, layer, .. } => {
                    let l = kv(*layer)?;
                    (
                        self.pipes.attention.get_bind_group_layout(0),
                        vec![params, meta()?, slot(*q), l.k.as_entire_binding(), l.v.as_entire_binding(), slot(*out)],
                    )
                }
                Dispatch::Gated { g, u, out, .. } => {
                    (self.pipes.gated.get_bind_group_layout(0), vec![params, slot(*g), slot(*u), slot(*out)])
                }
                Dispatch::Gather { x, out } => {
                    (self.pipes.gather.get_bind_group_layout(0), vec![params, meta()?, slot(*x), slot(*out)])
                }
            };
            let entries: Vec<wgpu::BindGroupEntry<'_>> = resources
                .into_iter()
                .enumerate()
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding: binding as u32, resource })
                .collect();
            out.push(device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("vk_step"), layout: &layout, entries: &entries }));
        }
        Ok(out)
    }
}

/// Validates the spec and expands each op into its kernel launches.
fn lower(vk: &VulkanContext, spec: &ProgramSpec) -> Result<Vec<Dispatch>> {
    let n = spec.values.len();
    let val = |v: usize| spec.values.get(v).copied().ok_or_else(|| anyhow!("value {v} out of range ({n} values)"));
    let vector_len = |name: &str| spec.vectors.get(name).map(Vec::len).ok_or_else(|| anyhow!("vector {name} missing"));
    let same_rows = |a: usize, b: usize| -> Result<()> {
        if val(a)?.rows != val(b)?.rows {
            return Err(anyhow!("values {a} and {b} have different row kinds"));
        }
        Ok(())
    };
    let mut out = Vec::with_capacity(spec.ops.len() * 2);
    for (i, op) in spec.ops.iter().enumerate() {
        let bad = |msg: String| anyhow!("device op {i} ({op:?}): {msg}");
        match op {
            DeviceOp::RmsNorm { x, weight, eps, out: o } => {
                let (xw, group) = (val(*x)?.width, vector_len(weight)?);
                if group == 0 || xw % group != 0 || val(*o)?.width != xw {
                    return Err(bad(format!("width {xw} vs norm weight {group}")));
                }
                same_rows(*x, *o)?;
                out.push(Dispatch::RmsNorm { x: *x, w: weight.clone(), out: *o, eps: *eps, group });
            }
            DeviceOp::AddRmsNorm { a, b, weight, eps, sum, out: o } => {
                let (aw, group) = (val(*a)?.width, vector_len(weight)?);
                if group == 0 || aw % group != 0 || [*b, *sum, *o].iter().any(|&v| val(v).map(|x| x.width) .ok() != Some(aw)) {
                    return Err(bad(format!("widths differ or norm weight {group} does not divide {aw}")));
                }
                for v in [*b, *sum, *o] {
                    same_rows(*a, v)?;
                }
                out.push(Dispatch::AddRmsNorm { a: *a, b: *b, w: weight.clone(), sum: *sum, out: *o, eps: *eps, group });
            }
            DeviceOp::MatMul { x, weight, bias, out: o } => {
                let w = vk.resident_weight(weight).ok_or_else(|| bad("weight is not resident".into()))?;
                if val(*x)?.width != w.k || val(*o)?.width != w.n || w.k % 4 != 0 {
                    return Err(bad(format!("x width {} / out width {} vs weight [{}, {}]", val(*x)?.width, val(*o)?.width, w.n, w.k)));
                }
                same_rows(*x, *o)?;
                let n_out = w.n;
                for piece in w.pieces {
                    out.push(Dispatch::MatMul { x: *x, w: piece, fmt: w.fmt, stride: n_out, k: w.k, out: *o });
                }
                if let Some(b) = bias {
                    if vector_len(b)? != n_out {
                        return Err(bad(format!("bias length {} != {n_out}", vector_len(b)?)));
                    }
                    out.push(Dispatch::Bias { bias: b.clone(), y: *o });
                }
            }
            DeviceOp::Rope { x, out: o, head_dim, rot_dim, neox, table } => {
                let xw = val(*x)?.width;
                let half = spec.rope_tables.get(*table).map(Vec::len).ok_or_else(|| bad("RoPE table missing".into()))?;
                if *head_dim == 0 || head_dim % 2 != 0 || xw % head_dim != 0 || rot_dim % 2 != 0 || rot_dim > head_dim || half * 2 != *rot_dim {
                    return Err(bad(format!("head dim {head_dim}, rotary dim {rot_dim}, width {xw}, table {half}")));
                }
                if val(*o)?.width != xw {
                    return Err(bad("output width differs".into()));
                }
                same_rows(*x, *o)?;
                out.push(Dispatch::Rope { x: *x, out: *o, head_dim: *head_dim, half, neox: *neox, table: *table });
            }
            DeviceOp::Attention { q, k, v, out: o, kv_layer, n_heads, n_kv_heads, head_dim, scale, window, softcap } => {
                let (nh, nkv, hd) = (*n_heads, *n_kv_heads, *head_dim);
                if hd == 0 || hd % 2 != 0 || hd > MAX_HEAD_DIM || nkv == 0 || nh % nkv != 0 {
                    return Err(bad(format!("{nh} heads / {nkv} KV heads of dim {hd} unsupported")));
                }
                if val(*q)?.width != nh * hd || val(*o)?.width != nh * hd || val(*k)?.width != nkv * hd || val(*v)?.width != nkv * hd {
                    return Err(bad("q/k/v/out widths do not match the head layout".into()));
                }
                for x in [*q, *k, *v, *o] {
                    if val(x)?.rows != Rows::Tokens {
                        return Err(bad("attention runs on token rows".into()));
                    }
                }
                out.push(Dispatch::KvWrite { k: *k, v: *v, layer: *kv_layer });
                out.push(Dispatch::Attention {
                    q: *q,
                    out: *o,
                    layer: *kv_layer,
                    nh,
                    nkv,
                    hd,
                    scale: *scale,
                    window: window.unwrap_or(0),
                    softcap: softcap.unwrap_or(0.0),
                });
            }
            DeviceOp::GatedAct { gate, up, act, out: o } => {
                let gw = val(*gate)?.width;
                if val(*up)?.width != gw || val(*o)?.width != gw {
                    return Err(bad("gate/up/out widths differ".into()));
                }
                same_rows(*gate, *up)?;
                same_rows(*gate, *o)?;
                out.push(Dispatch::Gated { g: *gate, u: *up, out: *o, act: *act });
            }
            DeviceOp::GatherLast { x, out: o } => {
                if val(*x)?.rows != Rows::Tokens || val(*o)?.rows != Rows::Seqs || val(*x)?.width != val(*o)?.width {
                    return Err(bad("gathers token rows into sequence rows of the same width".into()));
                }
                out.push(Dispatch::Gather { x: *x, out: *o });
            }
        }
    }
    Ok(out)
}
