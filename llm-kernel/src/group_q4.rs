//! Linear layers whose 4-bit weights share a scale and an offset per group of
//! inputs: AWQ, GPTQ, MLX and compressed-tensors checkpoints. A weight is
//! `scale * code + offset` with the checkpoint's own values; packing it into a
//! GGUF format instead would round it a second time, onto 32-value blocks.
//!
//! The CUDA kernel multiplies int8 activations (one scale per 32 values, as
//! GGUF kernels use) by the codes on tensor cores. Per group it needs the
//! integer products and the sum of the activations:
//! `sum(a * w) = scale * sum(a * code) + offset * sum(a)`.

use anyhow::{ensure, Result};
use candle_core::{Device, Tensor};

/// Outputs per tile of the packed layout.
const TILE: usize = 16;
/// Inputs per packed chunk.
const CHUNK: usize = 64;
/// Inputs per block of the activation quantizer. Inputs are padded to it with
/// zeros and outputs to whole tiles, so any layer shape fits.
const INPUT_BLOCK: usize = 128;

/// Unpacked weights on the host.
pub struct GroupCodes {
    /// `[out, in]`, 0..=15.
    pub codes: Vec<u8>,
    /// `[out, in / group]`
    pub scales: Vec<f32>,
    /// `[out, in / group]`
    pub offsets: Vec<f32>,
    pub out_features: usize,
    pub in_features: usize,
    pub group: usize,
}

impl GroupCodes {
    pub fn zeros(out_features: usize, in_features: usize, group: usize) -> Self {
        let groups = out_features * in_features.div_ceil(group.max(1));
        Self {
            codes: vec![0; out_features * in_features],
            scales: vec![0.0; groups],
            offsets: vec![0.0; groups],
            out_features,
            in_features,
            group,
        }
    }

    /// Bytes [`GroupQ4::pack`] will place on the device.
    pub fn packed_bytes(&self) -> usize {
        let (n, k) = (self.out_features.next_multiple_of(TILE), self.in_features.next_multiple_of(INPUT_BLOCK));
        n * k / 2 + n * (k / self.kernel_group().unwrap_or(INPUT_BLOCK)) * 8
    }

    /// Inputs per scale as the kernel sees them: the longest of 128, 64 and
    /// 32 that no group boundary cuts. `None` for finer groups.
    fn kernel_group(&self) -> Option<usize> {
        if self.group == 0 {
            return None;
        }
        if self.group >= self.in_features {
            return Some(INPUT_BLOCK); // one group per output
        }
        [INPUT_BLOCK, 64, 32].into_iter().find(|g| self.group % g == 0)
    }

    /// Groups per output; the last may be shorter.
    fn groups(&self) -> usize {
        self.in_features.div_ceil(self.group.max(1))
    }

    /// `[out, in]` F32 on the host.
    pub fn dequantize(&self) -> Result<Tensor> {
        self.dequantize_rows(0, self.out_features)
    }

    /// Outputs `start..start + n` of [`Self::dequantize`].
    pub fn dequantize_rows(&self, start: usize, n: usize) -> Result<Tensor> {
        let (k, g) = (self.in_features, self.groups());
        ensure!(
            self.codes.len() == self.out_features * k && self.scales.len() == self.out_features * g && self.offsets.len() == self.scales.len(),
            "group-quantized weight {}x{k} (group {}): wrong number of codes or scales", self.out_features, self.group
        );
        ensure!(start + n <= self.out_features, "outputs {start}+{n} of {}", self.out_features);
        let mut w = Vec::with_capacity(n * k);
        for (o, row) in self.codes.chunks_exact(k.max(1)).enumerate().skip(start).take(n) {
            for (i, codes) in row.chunks(self.group.max(1)).enumerate() {
                let (scale, offset) = (self.scales[o * g + i], self.offsets[o * g + i]);
                w.extend(codes.iter().map(|&c| scale * c as f32 + offset));
            }
        }
        Ok(Tensor::from_vec(w, (n, k), &Device::Cpu)?)
    }

    /// Whether the kernel takes this layer on `device`.
    pub fn fits(&self, device: &Device) -> bool {
        has_kernel(device) && self.kernel_group().is_some() && self.in_features > 0 && self.out_features > 0
    }
}

/// Weights packed for the kernel, on its device.
#[derive(Clone, Debug)]
pub struct GroupQ4 {
    /// U32 `[tiles, padded in / 8 * 16]`: per 16 outputs and 64 inputs, 16 bytes for
    /// each of a warp's 32 threads, in the order it multiplies them.
    codes: Tensor,
    /// F32 `[tiles, groups * 32]`: per 16 outputs and group, for outputs `r`
    /// and `r + 8`: both scales, then both offsets.
    affine: Tensor,
    out_features: usize,
    in_features: usize,
    /// Inputs per scale in `affine`: 32, 64 or 128.
    group: usize,
}

/// Whether `device` runs the kernel: int8 `m16n8k16` products need sm_80.
pub fn has_kernel(device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = device {
        return crate::fused_delta::nvrtc_available() && cuda::supported(d);
    }
    let _ = device;
    false
}

/// Weights in the kernel's layout, still on the host.
pub struct PackedCodes {
    codes: Vec<u32>,
    affine: Vec<f32>,
    tiles: usize,
    out_features: usize,
    in_features: usize,
    group: usize,
}

impl PackedCodes {
    pub fn new(w: &GroupCodes) -> Result<Self> {
        let (n, k) = (w.out_features, w.in_features);
        let Some(group) = w.kernel_group() else {
            anyhow::bail!("group-quantized weight {n}x{k} (group {}) has no kernel here", w.group)
        };
        let source_groups = w.groups();
        ensure!(
            w.codes.len() == n * k && w.scales.len() == n * source_groups && w.offsets.len() == n * source_groups,
            "group-quantized weight {n}x{k} (group {}): wrong number of codes or scales", w.group
        );
        let padded = k.next_multiple_of(INPUT_BLOCK);
        let (tiles, groups) = (n.div_ceil(TILE), padded / group);
        let per_tile = padded / 8 * TILE;
        let mut codes = vec![0u32; tiles * per_tile];
        // The tile's rows, padded with zeros to whole input blocks.
        let mut rows = vec![0u8; TILE * padded];
        for (t, out) in codes.chunks_exact_mut(per_tile).enumerate() {
            for (row, to) in rows.chunks_exact_mut(padded).enumerate() {
                match t * TILE + row {
                    o if o < n => to[..k].copy_from_slice(&w.codes[o * k..(o + 1) * k]),
                    _ => to.fill(0),
                }
            }
            let four = |row: usize, i: usize| {
                let b = &rows[row * padded + i..row * padded + i + 4];
                u32::from_le_bytes([b[0], b[1], b[2], b[3]]) & 0x0f0f_0f0f
            };
            for (c, chunk) in out.chunks_exact_mut(CHUNK * TILE / 8).enumerate() {
                for (i, word) in chunk.iter_mut().enumerate() {
                    // Thread `lane` holds outputs r and r + 8 and four inputs
                    // of every 16; `step` counts the 16s.
                    let (lane, step) = (i / 4, i % 4);
                    let (r, q) = (lane / 4, lane % 4);
                    let first = c * CHUNK + step * 16 + q * 4;
                    *word = four(r, first) | four(r + 8, first) << 4;
                }
            }
        }
        let mut affine = Vec::with_capacity(tiles * groups * 32);
        for t in 0..tiles {
            for g in 0..groups {
                for r in 0..8 {
                    // Scale and offset of an output's group; padding is zero.
                    let at = |row: usize| match (t * TILE + row, g * group / w.group) {
                        (o, sg) if o < n && sg < source_groups => (w.scales[o * source_groups + sg], w.offsets[o * source_groups + sg]),
                        _ => (0.0, 0.0),
                    };
                    let (a, b) = (at(r), at(r + 8));
                    affine.extend([a.0, b.0, a.1, b.1]);
                }
            }
        }
        Ok(Self { codes, affine, tiles, out_features: n, in_features: k, group })
    }

    pub fn size_in_bytes(&self) -> usize {
        (self.codes.len() + self.affine.len()) * 4
    }

    pub fn upload(self, device: &Device) -> Result<GroupQ4> {
        let t = self.tiles.max(1);
        let (c, a) = (self.codes.len() / t, self.affine.len() / t);
        Ok(GroupQ4 {
            codes: Tensor::from_vec(self.codes, (self.tiles, c), device)?,
            affine: Tensor::from_vec(self.affine, (self.tiles, a), device)?,
            out_features: self.out_features,
            in_features: self.in_features,
            group: self.group,
        })
    }
}

impl GroupQ4 {
    pub fn pack(w: &GroupCodes, device: &Device) -> Result<Self> {
        ensure!(w.fits(device), "group-quantized weight {}x{} (group {}) has no kernel here", w.out_features, w.in_features, w.group);
        PackedCodes::new(w)?.upload(device)
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn size_in_bytes(&self) -> usize {
        4 * (self.codes.elem_count() + self.affine.elem_count())
    }

    pub fn device(&self) -> &Device {
        self.codes.device()
    }

    /// The layers stacked along their outputs; `None` if they differ in
    /// inputs or group or cannot be stacked.
    pub fn stack(parts: &[&GroupQ4]) -> Result<Option<Self>> {
        let Some(first) = parts.first() else { return Ok(None) };
        // Only the last part may end inside a tile.
        let whole = parts.iter().rev().skip(1).all(|p| p.out_features % TILE == 0);
        if !whole || parts.iter().any(|p| p.in_features != first.in_features || p.group != first.group) {
            return Ok(None);
        }
        let cat = |f: fn(&GroupQ4) -> &Tensor| Tensor::cat(&parts.iter().map(|p| f(p)).collect::<Vec<_>>(), 0);
        Ok(Some(Self {
            codes: cat(|p| &p.codes)?,
            affine: cat(|p| &p.affine)?,
            out_features: parts.iter().map(|p| p.out_features).sum(),
            ..**first
        }))
    }

    /// `[start, start + len)` of the outputs, sharing memory.
    pub fn narrow_outputs(&self, start: usize, len: usize) -> Result<Self> {
        ensure!(
            start % TILE == 0 && (len % TILE == 0 || start + len == self.out_features),
            "outputs {start}+{len} cut a tile of {TILE}"
        );
        Ok(Self {
            codes: self.codes.narrow(0, start / TILE, len.div_ceil(TILE))?,
            affine: self.affine.narrow(0, start / TILE, len.div_ceil(TILE))?,
            out_features: len,
            ..*self
        })
    }

    /// `[out, in]` F32 on the host.
    pub fn dequantize(&self) -> Result<Tensor> {
        let (n, k) = (self.out_features, self.in_features);
        let padded = k.next_multiple_of(INPUT_BLOCK);
        let groups = padded / self.group;
        let codes: Vec<u32> = self.codes.flatten_all()?.to_vec1()?;
        let affine: Vec<f32> = self.affine.flatten_all()?.to_vec1()?;
        let mut w = vec![0f32; n * k];
        for (i, word) in codes.iter().enumerate() {
            let (t, i) = (i / (padded / 8 * TILE), i % (padded / 8 * TILE));
            let (c, i) = (i / 128, i % 128);
            let (r, q, step) = (i / 16, i / 4 % 4, i % 4);
            for b in 0..4 {
                let input = c * CHUNK + step * 16 + q * 4 + b;
                let af = &affine[((t * groups + input / self.group) * 8 + r) * 4..][..4];
                let byte = word >> (8 * b) & 255;
                for (o, scale, code, offset) in [(r, af[0], byte & 15, af[2]), (r + 8, af[1], byte >> 4, af[3])] {
                    if t * TILE + o < n && input < k {
                        w[(t * TILE + o) * k + input] = scale * code as f32 + offset;
                    }
                }
            }
        }
        Ok(Tensor::from_vec(w, (n, k), &Device::Cpu)?)
    }

    /// `x @ w^T` over the last dimension of `x`, in `x`'s dtype.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut dims = x.dims().to_vec();
        match dims.last_mut() {
            Some(l) if *l == self.in_features => *l = self.out_features,
            _ => anyhow::bail!("matmul: input {dims:?} does not end in {}", self.in_features),
        }
        Ok(self.run(x, None, &[self.out_features])?.reshape(dims)?)
    }

    /// `x @ w^T + bias` for `x` `[rows, in]`, cut by columns into contiguous
    /// `[rows, sizes[i]]` tensors: the outputs of layers stacked with
    /// [`GroupQ4::stack`]. At most [`MAX_SPLIT`](crate::fused_step::MAX_SPLIT) parts.
    pub fn forward_split(&self, x: &Tensor, bias: Option<&Tensor>, sizes: &[usize]) -> Result<Vec<Tensor>> {
        let (rows, k) = x.dims2()?;
        ensure!(k == self.in_features, "matmul: input {:?} does not end in {}", x.dims(), self.in_features);
        ensure!(
            !sizes.is_empty() && sizes.len() <= crate::fused_step::MAX_SPLIT && sizes.iter().sum::<usize>() == self.out_features,
            "sizes {sizes:?} do not partition {} outputs", self.out_features
        );
        ensure!(bias.is_none_or(|b| b.dims() == [self.out_features]), "bias {:?} for {} outputs", bias.map(Tensor::dims), self.out_features);
        let flat = self.run(x, bias, sizes)?;
        let mut at = 0;
        sizes
            .iter()
            .map(|&s| {
                let part = flat.narrow(0, at, rows * s)?.reshape((rows, s))?;
                at += rows * s;
                Ok(part)
            })
            .collect()
    }

    #[cfg(feature = "cuda")]
    fn run(&self, x: &Tensor, bias: Option<&Tensor>, sizes: &[usize]) -> Result<Tensor> {
        cuda::forward(self, x, bias, sizes)
    }

    #[cfg(not(feature = "cuda"))]
    fn run(&self, _x: &Tensor, _bias: Option<&Tensor>, _sizes: &[usize]) -> Result<Tensor> {
        anyhow::bail!("group-quantized 4-bit weights need a CUDA build")
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use anyhow::{anyhow, bail};
    use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaSlice, LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
    use candle_core::{CudaDevice, DType, Storage};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    /// `NT`: 8-row blocks per row tile. `MT`: 16-output tiles per block. `GROUP`: inputs per weight scale.
    /// Fragment layouts: PTX ISA, "Matrix Fragments for mma.m16n8k16 with
    /// integer type".
    const SOURCE: &str = r#"
#if BF16
typedef unsigned short T;
__device__ __forceinline__ float load(T v) { return __int_as_float((int)((unsigned int)v << 16)); }
__device__ __forceinline__ T store(float f) {
    unsigned int u = (unsigned int)__float_as_int(f);
    return f != f ? 0x7fc0 : (T)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
#else
typedef float T;
__device__ __forceinline__ float load(T v) { return v; }
__device__ __forceinline__ T store(float f) { return f; }
#endif

// One row and 128 inputs per block, 4 inputs per thread. `y` keeps rows but
// orders every 64 inputs by the thread that multiplies them.
extern "C" __global__ void group_quantize(const T* __restrict__ x, signed char* __restrict__ y, float* __restrict__ scale, float* __restrict__ sums, int k, int real_k) {
    const long long row = blockIdx.x;
    const int at = blockIdx.y * 128 + threadIdx.x * 4;
    float v[4], amax = 0.f;
    for (int i = 0; i < 4; ++i) { v[i] = at + i < real_k ? load(x[row * real_k + at + i]) : 0.f; amax = fmaxf(amax, fabsf(v[i])); }
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const float inv = amax > 0.f ? 127.f / amax : 0.f, d = amax / 127.f;
    int sum = 0;
    unsigned int packed = 0;
    for (int i = 0; i < 4; ++i) { const int q = (int)roundf(v[i] * inv); sum += q; packed |= (unsigned int)(q & 255) << (8 * i); }
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    const int p = at & 63;
    *(unsigned int*)(y + row * k + (at - p) + (p / 4 % 4) * 16 + (p / 16) * 4) = packed;
    if (at % 32 == 0) scale[row * (k / 32) + at / 32] = d;
    float s = d * (float)sum;
    for (int o = 8; o < GROUP / 4; o <<= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if (at % GROUP == 0) sums[row * (k / GROUP) + at / GROUP] = s;
}

__device__ __forceinline__ void mma(int c[4], unsigned int a0, unsigned int a1, unsigned int b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

// Integer sums start at the bits of 1.5 * 2^23. Adding n < 2^22 to those gives
// the bits of 1.5 * 2^23 + n, so a subtraction converts them: int-to-float
// instructions run at a fraction of its rate and would cost as much as the
// products. 32 products of 127 * 15 stay below 2^16.
#define FLOAT_BASE 0x4B400000
__device__ __forceinline__ float to_float(int biased) { return __int_as_float(biased) - 12582912.f; }

extern __shared__ float partial[];

// 16 * MT outputs and up to 8 * NT rows per block. Its warps share the inputs
// out between them and add up their results at the end.
// Inputs are taken in blocks of one group, or of two groups of 32.
#if GROUP == 32
#define BLOCK 64
#define PARTS 2
#else
#define BLOCK GROUP
#define PARTS 1
#endif
#define EACH for (int m = 0; m < MT; ++m) for (int t = 0; t < NT; ++t) for (int i = 0; i < 4; ++i)
extern "C" __global__ void group_matmul(const uint4* __restrict__ codes, const float4* __restrict__ affine, const signed char* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ sums, const T* __restrict__ bias, T* __restrict__ out, int k, int n, int rows, int blocks_per_warp, int has_bias, int e0, int e1, int e2) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = lane >> 2, q = lane & 3;
    const int tile = blockIdx.x * MT, tiles = (n + 15) / 16, row0 = blockIdx.y * NT * 8, groups = k / GROUP;
    const int first = warp * blocks_per_warp, last = min(first + blocks_per_warp, k / BLOCK);
    const unsigned int low = 0x0f0f0f0f;
    float acc[MT][NT][4];
    #pragma unroll
    EACH acc[m][t][i] = 0.f;
    // A tile past the last one repeats it and is not stored.
    const uint4* cp[MT];
    const float4* ap[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const long long at = min(tile + m, tiles - 1);
        cp[m] = codes + at * (k / 64) * 32 + lane;
        ap[m] = affine + at * groups * 8 + r;
    }
    const signed char* xp = x + (long long)(row0 + r) * k + q * 16;
    const float* dp = scale + (long long)(row0 + 2 * q) * (k / 32);
    const float* sp = sums + (long long)(row0 + 2 * q) * groups;
    for (int b = first; b < last; ++b) {
        // Products of a block's groups, scaled by the activations only.
        float sum[PARTS][MT][NT][4];
        #pragma unroll
        for (int p = 0; p < PARTS; ++p) EACH sum[p][m][t][i] = 0.f;
        #pragma unroll
        for (int h = 0; h < BLOCK / 64; ++h) {
            const int c = b * (BLOCK / 64) + h;
            uint4 w[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) w[m] = cp[m][(long long)c * 32];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint4 a = *(const uint4*)(xp + (long long)t * 8 * k + c * 64);
                const float2 d0 = *(const float2*)(dp + (long long)t * 8 * (k / 32) + c * 2);
                const float2 d1 = *(const float2*)(dp + (long long)(t * 8 + 1) * (k / 32) + c * 2);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int i0[4] = {FLOAT_BASE, FLOAT_BASE, FLOAT_BASE, FLOAT_BASE};
                    int i1[4] = {FLOAT_BASE, FLOAT_BASE, FLOAT_BASE, FLOAT_BASE};
                    mma(i0, w[m].x & low, (w[m].x >> 4) & low, a.x);
                    mma(i0, w[m].y & low, (w[m].y >> 4) & low, a.y);
                    mma(i1, w[m].z & low, (w[m].z >> 4) & low, a.z);
                    mma(i1, w[m].w & low, (w[m].w >> 4) & low, a.w);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 d = i & 1 ? d1 : d0;
                        sum[0][m][t][i] = fmaf(d.x, to_float(i0[i]), sum[0][m][t][i]);
                        sum[PARTS - 1][m][t][i] = fmaf(d.y, to_float(i1[i]), sum[PARTS - 1][m][t][i]);
                    }
                }
            }
        }
        #pragma unroll
        for (int p = 0; p < PARTS; ++p) {
            const int g = b * PARTS + p;
            float s[NT][2];
            #pragma unroll
            for (int t = 0; t < NT; ++t) for (int i = 0; i < 2; ++i) s[t][i] = sp[(long long)(t * 8 + i) * groups + g];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float4 f = ap[m][(long long)g * 8];
                #pragma unroll
                for (int t = 0; t < NT; ++t)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        acc[m][t][i] = fmaf(i < 2 ? f.x : f.y, sum[p][m][t][i], fmaf(i < 2 ? f.z : f.w, s[t][i & 1], acc[m][t][i]));
            }
        }
    }
    const int warps = blockDim.x >> 5, stride = 32 * MT * NT * 4;
    if (warps > 1) {
        #pragma unroll
        EACH partial[warp * stride + ((m * NT + t) * 4 + i) * 32 + lane] = acc[m][t][i];
        __syncthreads();
        if (warp != 0) return;
        for (int o = 1; o < warps; ++o) {
            #pragma unroll
            EACH acc[m][t][i] += partial[o * stride + ((m * NT + t) * 4 + i) * 32 + lane];
        }
    }
    #pragma unroll
    EACH {
        const long long row = row0 + t * 8 + 2 * q + (i & 1);
        const int col = (tile + m) * 16 + r + (i >> 1) * 8;
        if (row >= rows || col >= n) continue;
        // Columns [c0, c1) form one part, stored contiguously after the
        // parts before it.
        const int c0 = col < e0 ? 0 : col < e1 ? e0 : col < e2 ? e1 : e2;
        const int c1 = col < e0 ? e0 : col < e1 ? e1 : col < e2 ? e2 : n;
        out[(long long)rows * c0 + row * (c1 - c0) + (col - c0)] = store(has_bias ? acc[m][t][i] + load(bias[col]) : acc[m][t][i]);
    }
}
"#;

    /// 16-output tiles per block (`MT`).
    const BLOCK_TILES: usize = 2;
    /// Most 8-row blocks per row tile (`NT`); more run out of registers.
    const MAX_ROW_BLOCKS: usize = 4;

    fn attribute(d: &CudaDevice, a: sys::CUdevice_attribute) -> Result<i32> {
        let cu = d.cuda_stream().context().cu_device();
        // SAFETY: `cu` is the device of a live context.
        unsafe { result::device::get_attribute(cu, a) }.map_err(|e| anyhow!("CUDA device attribute: {e:?}"))
    }

    pub(super) fn supported(d: &CudaDevice) -> bool {
        attribute(d, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).is_ok_and(|m| m >= 8)
    }

    /// Module name and PTX for one variant, compiled on first use.
    fn module(bf16: bool, nt: usize, mt: usize, group: usize) -> Result<(&'static str, Arc<str>)> {
        type Cache = HashMap<(bool, usize, usize, usize), (&'static str, Arc<str>)>;
        static PTX: OnceLock<Mutex<Cache>> = OnceLock::new();
        let mut cache = PTX.get_or_init(Default::default).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        if let Some(m) = cache.get(&(bf16, nt, mt, group)) {
            return Ok(m.clone());
        }
        let src = format!("#define BF16 {}\n#define NT {nt}\n#define MT {mt}\n#define GROUP {group}\n{SOURCE}", bf16 as u8);
        // Tensor-core instructions are rejected below sm_80.
        let opts = CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let ptx: Arc<str> = compile_ptx_with_opts(src, opts)
            .map_err(|e| anyhow!("NVRTC compile of group_matmul failed: {e:?}"))?
            .to_src()
            .into();
        // One short string per variant, for the life of the process.
        let name: &'static str = Box::leak(format!("llm_group_q4_{}_{nt}_{mt}_{group}", bf16 as u8).into_boxed_str());
        cache.insert((bf16, nt, mt, group), (name, ptx.clone()));
        Ok((name, ptx))
    }

    /// Warps that split a block's inputs between them. With few blocks per
    /// multiprocessor, more warps are needed to keep enough weight reads in
    /// flight; with many they only add work. Measured under sustained load:
    /// a run of milliseconds ends before the GPU reaches its power limit and
    /// favours other choices than a server sees.
    fn warps(blocks: usize, d: &CudaDevice) -> Result<usize> {
        let sms = attribute(d, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?.max(1) as usize;
        Ok(match blocks / sms {
            0..4 => 4,
            4..8 => 2,
            _ => 1,
        })
    }

    /// Largest scratch buffer kept between calls.
    const KEEP_BYTES: usize = 64 << 20;

    /// One buffer per stream for quantized activations. Work on a stream runs
    /// in launch order, so the next product may overwrite it as soon as this
    /// one is launched. Allocating it anew for every layer would put several
    /// allocator calls between kernels, each of which idles the GPU for a
    /// microsecond or more.
    ///
    /// Not used while a CUDA graph is recorded: the graph would keep the
    /// address of a buffer that may be replaced later. Allocations made then
    /// belong to the graph.
    type Scratch = HashMap<usize, CudaSlice<f32>>;
    static SCRATCH: OnceLock<Mutex<Scratch>> = OnceLock::new();

    /// Whether launches on the device's stream are being recorded.
    fn recording(d: &CudaDevice) -> Result<bool> {
        let stream = d.cuda_stream();
        // SAFETY: the handle belongs to a live stream.
        let status = unsafe { result::stream::is_capturing(stream.cu_stream()) }.map_err(|e| anyhow!("CUDA stream state: {e:?}"))?;
        Ok(status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    }

    /// `x * w' + bias`, `[rows, sum(sizes)]`, one flat tensor holding a
    /// contiguous `[rows, size]` block for every entry of `sizes`.
    pub(super) fn forward(w: &GroupQ4, x: &Tensor, bias: Option<&Tensor>, sizes: &[usize]) -> Result<Tensor> {
        let Device::Cuda(cd) = x.device() else { bail!("CUDA tensor expected") };
        let (n, k) = (w.out_features, w.in_features);
        let rows = x.elem_count() / k;
        if rows == 0 {
            return Ok(Tensor::zeros(0, x.dtype(), x.device())?);
        }
        // Exclusive end column of parts 0..3; unused parts end at n.
        let mut ends = [n as i32; 3];
        let mut at = 0;
        for (e, s) in ends.iter_mut().zip(sizes) {
            at += *s as i32;
            *e = at;
        }
        let dt = if x.dtype() == DType::BF16 { DType::BF16 } else { DType::F32 };
        let xc = x.to_dtype(dt)?.contiguous()?;
        let bias = bias.map(|b| b.to_device(x.device())?.to_dtype(dt)?.contiguous()).transpose()?;
        let has_bias = bias.is_some() as i32;
        let bias = bias.unwrap_or_else(|| xc.clone()); // never read without a bias
        let (nt, mt) = (rows.div_ceil(8).next_power_of_two().min(MAX_ROW_BLOCKS), BLOCK_TILES);
        let (name, ptx) = module(dt == DType::BF16, nt, mt, w.group)?;
        let quantize = cd.get_or_load_custom_func("group_quantize", name, &ptx)?;
        let matmul = cd.get_or_load_custom_func("group_matmul", name, &ptx)?;
        let real_k = k as i32;
        let k = k.next_multiple_of(INPUT_BLOCK);
        let groups = k / w.group;
        // The product reads whole row tiles; what lies past `rows` is never
        // stored.
        let padded = rows.next_multiple_of(8 * nt);
        // SAFETY: the kernel writes all rows * n values.
        let out = unsafe { Tensor::empty(rows * n, dt, x.device())? };
        // Codes (one byte per input), one scale per 32 inputs, one sum per group.
        let (codes_end, scales_end) = (padded * k / 4, padded * k / 4 + padded * k / 32);
        let len = scales_end + padded * groups;
        // Held until both kernels are launched, so that no other thread's
        // quantized activations land between them.
        let recording = recording(cd)?;
        let mut kept = SCRATCH.get_or_init(Default::default).lock().map_err(|_| anyhow!("scratch poisoned"))?;
        let stream = Arc::as_ptr(&cd.cuda_stream()) as usize;
        let reusable = if recording { None } else { kept.remove(&stream).filter(|s| s.len() >= len) };
        let scratch = match reusable {
            Some(s) => s,
            // SAFETY: written for all `rows` before the product reads it.
            None => unsafe { cd.alloc::<f32>(len)? },
        };
        let (codes, scales, sums) = (scratch.slice(..codes_end), scratch.slice(codes_end..scales_end), scratch.slice(scales_end..len));
        {
            let (xs, os, bs) = (xc.storage_and_layout(), out.storage_and_layout(), bias.storage_and_layout());
            let (cs, fs) = (w.codes.storage_and_layout(), w.affine.storage_and_layout());
            let (Storage::Cuda(xb), Storage::Cuda(ob), Storage::Cuda(bb), Storage::Cuda(cb), Storage::Cuda(fb)) =
                (&*xs.0, &*os.0, &*bs.0, &*cs.0, &*fs.0)
            else {
                bail!("expected CUDA storage")
            };
            let cv = cb.as_cuda_slice::<u32>()?.slice(cs.1.start_offset()..);
            let fv = fb.as_cuda_slice::<f32>()?.slice(fs.1.start_offset()..);
            let (ki, ni, ri) = (k as i32, n as i32, rows as i32);
            let (grid_n, grid_rows) = ((n.div_ceil(TILE)).div_ceil(mt), rows.div_ceil(8 * nt));
            let warps = warps(grid_n * grid_rows, cd)?.min(k / w.group.max(CHUNK));
            let per_warp = (k / w.group.max(CHUNK)).div_ceil(warps) as i32;
            let grid_q = LaunchConfig { grid_dim: (rows as u32, (k / INPUT_BLOCK) as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
            let grid_m = LaunchConfig {
                grid_dim: (grid_n as u32, grid_rows as u32, 1),
                block_dim: (32 * warps as u32, 1, 1),
                shared_mem_bytes: (warps * 32 * mt * nt * 4 * 4) as u32,
            };
            macro_rules! launch {
                ($t:ty) => {{
                    let xv = xb.as_cuda_slice::<$t>()?.slice(xs.1.start_offset()..);
                    let ov = ob.as_cuda_slice::<$t>()?.slice(os.1.start_offset()..);
                    let bv = bb.as_cuda_slice::<$t>()?.slice(bs.1.start_offset()..);
                    let mut l = quantize.builder();
                    l.arg(&xv).arg(&codes).arg(&scales).arg(&sums).arg(&ki).arg(&real_k);
                    // SAFETY: args match `group_quantize`; k is real_k
                    // padded to 128, x holds rows * real_k values and the
                    // outputs were sized for rows * k.
                    unsafe { l.launch(grid_q) }.map_err(|e| anyhow!("group_quantize launch: {e:?}"))?;
                    let mut l = matmul.builder();
                    l.arg(&cv).arg(&fv).arg(&codes).arg(&scales).arg(&sums).arg(&bv).arg(&ov).arg(&ki).arg(&ni).arg(&ri).arg(&per_warp);
                    l.arg(&has_bias).arg(&ends[0]).arg(&ends[1]).arg(&ends[2]);
                    // SAFETY: args match `group_matmul`; `pack` padded the
                    // weight to whole tiles and to k inputs, a bias has n values,
                    // the ends do not exceed n, and `partial` holds every
                    // warp's 32 * mt * nt * 4 floats.
                    unsafe { l.launch(grid_m) }.map_err(|e| anyhow!("group_matmul launch: {e:?}"))?;
                }};
            }
            if dt == DType::BF16 {
                launch!(half::bf16)
            } else {
                launch!(f32)
            }
        }
        if !recording && scratch.len() * 4 <= KEEP_BYTES {
            kept.insert(stream, scratch);
        }
        Ok(out.to_dtype(x.dtype())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(n: usize, k: usize, group: usize) -> GroupCodes {
        let mut s = 0x9e37_79b9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let groups = n * k.div_ceil(group);
        let scales: Vec<f32> = (0..groups).map(|_| 0.001 + (next() % 1000) as f32 * 1e-5).collect();
        let offsets = scales.iter().map(|s| -s * (next() % 16) as f32).collect();
        GroupCodes { codes: (0..n * k).map(|_| (next() >> 7) as u8 & 15).collect(), scales, offsets, out_features: n, in_features: k, group }
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use super::*;
        use candle_core::DType;

        fn error(a: &Tensor, b: &Tensor) -> Result<f32> {
            let d = (a - b)?.sqr()?.mean_all()?.to_scalar::<f32>()?;
            Ok((d / b.sqr()?.mean_all()?.to_scalar::<f32>()?).sqrt())
        }

        /// Normally distributed, the same on every run.
        fn noise(rows: usize, k: usize) -> Result<Tensor> {
            let mut s = (rows * 7919 + k) as u32 | 1;
            let mut uniform = || {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as f32 / u32::MAX as f32
            };
            let v: Vec<f32> = (0..rows * k).map(|_| (0..12).map(|_| uniform()).sum::<f32>() - 6.0).collect();
            Ok(Tensor::from_vec(v, (rows, k), &Device::Cpu)?)
        }

        #[test]
        fn packing_keeps_every_value_and_products_match() -> Result<()> {
            let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
            if !has_kernel(&dev) {
                return Ok(());
            }
            for (n, k, group) in [
                (48, 256, 128),
                (256, 1536, 128),
                (32, 896, 64),
                (16, 1024, 256),
                (64, 512, 32),
                // Nothing divides anything: odd widths, a short last group,
                // one scale per output.
                (50, 300, 128),
                (37, 1000, 32),
                (100, 777, 777),
            ] {
                let w = random(n, k, group);
                let q = GroupQ4::pack(&w, &dev)?;
                let dense = w.dequantize()?;
                assert_eq!(q.dequantize()?.to_vec2::<f32>()?, dense.to_vec2::<f32>()?, "{n}x{k}/{group}");
                for rows in [1usize, 7, 8, 9, 24, 64, 65, 150] {
                    let x = noise(rows, k)?;
                    let want = x.matmul(&dense.t()?)?;
                    for dt in [DType::F32, DType::BF16] {
                        let y = q.forward(&x.to_device(&dev)?.to_dtype(dt)?)?;
                        assert_eq!((y.dims(), y.dtype()), (&[rows, n][..], dt));
                        // int8 activations cost about 0.8% here, as with GGUF;
                        // a few rows scatter around that.
                        let limit = if rows < 24 { 0.02 } else { 0.012 };
                        let e = error(&y.to_device(&Device::Cpu)?.to_dtype(DType::F32)?, &want)?;
                        assert!(e < limit, "{n}x{k}/{group} rows {rows} {dt:?}: error {e}");
                    }
                }
                let bias = Tensor::randn(0f32, 1.0, n, &dev)?.to_dtype(DType::BF16)?;
                let sizes = [n / 3, n / 5, n - n / 3 - n / 5];
                for rows in [1usize, 65] {
                    let x = Tensor::randn(0f32, 1.0, (rows, k), &dev)?;
                    for b in [None, Some(&bias)] {
                        let whole = q.forward(&x)?;
                        let whole = match b {
                            Some(b) => whole.broadcast_add(&b.to_dtype(DType::F32)?)?,
                            None => whole,
                        };
                        let mut at = 0;
                        for (p, s) in q.forward_split(&x, b, &sizes)?.iter().zip(sizes) {
                            assert_eq!(p.to_vec2::<f32>()?, whole.narrow(1, at, s)?.to_vec2::<f32>()?);
                            at += s;
                        }
                    }
                }
                let first = n / 2 / TILE * TILE;
                let (a, b) = (q.narrow_outputs(0, first)?, q.narrow_outputs(first, n - first)?);
                let both = GroupQ4::stack(&[&a, &b])?.ok_or_else(|| anyhow::anyhow!("same shape"))?;
                let x = Tensor::randn(0f32, 1.0, (3, k), &dev)?;
                assert_eq!(both.forward(&x)?.to_vec2::<f32>()?, q.forward(&x)?.to_vec2::<f32>()?);
            }
            Ok(())
        }

        /// `cargo test --release -- --ignored --nocapture group_q4_time`
        #[test]
        #[ignore = "measurement"]
        fn group_q4_time() -> Result<()> {
            use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
            let dev = Device::new_cuda(0)?;
            for (n, k) in [(8960usize, 1536usize), (1536, 8960), (1536, 1536), (256, 1536)] {
                let w = random(n, k, 128);
                // Enough copies that no weight is still in the L2 cache when
                // its turn comes again, as in a model.
                let copies = (64usize << 20).div_ceil(n * k / 2);
                let many = |f: &dyn Fn() -> Result<Tensor>| (0..copies).map(|_| f()).collect::<Result<Vec<_>>>();
                let q = (0..copies).map(|_| GroupQ4::pack(&w, &dev)).collect::<Result<Vec<_>>>()?;
                let host = w.dequantize()?;
                let g = (0..copies)
                    .map(|_| Ok(QMatMul::from_qtensor(QTensor::quantize_onto(&host, GgmlDType::Q4_0, &dev)?)?))
                    .collect::<Result<Vec<_>>>()?;
                let d = many(&|| Ok(host.to_device(&dev)?.to_dtype(DType::BF16)?))?;
                for rows in [1usize, 8, 32, 64, 512] {
                    let x = Tensor::randn(0f32, 1.0, (rows, k), &dev)?.to_dtype(DType::BF16)?;
                    // Runs for over a second: a GPU at its power limit slows
                    // down, which a burst of milliseconds never shows.
                    let time = |f: &dyn Fn(usize) -> Result<Tensor>| -> Result<f64> {
                        let mut per_call = 0.0;
                        for seconds in [0.7, 0.8] {
                            let (t, mut calls) = (std::time::Instant::now(), 0);
                            while t.elapsed().as_secs_f64() < seconds {
                                for c in 0..copies {
                                    f(c)?;
                                }
                                calls += copies;
                                dev.synchronize()?;
                            }
                            per_call = t.elapsed().as_secs_f64() * 1e6 / calls as f64;
                        }
                        Ok(per_call)
                    };
                    let a = time(&|c| q[c].forward(&x))?;
                    let (b, c) = if std::env::var("GQ_ONLY").is_ok() {
                        (0.0, 0.0)
                    } else {
                        (
                            time(&|c| Ok(crate::moe::qmatmul_forward_any(&g[c], &x.to_dtype(DType::F32)?)?.to_dtype(DType::BF16)?))?,
                            time(&|c| Ok(x.matmul(&d[c].t()?)?))?,
                        )
                    };
                    println!("{k:>5}->{n:<5} rows {rows:<4} group-q4 {a:6.1} us   q4_0 {b:6.1} us   bf16 {c:6.1} us");
                }
            }
            Ok(())
        }
    }

    #[test]
    fn codes_dequantize_by_group() -> Result<()> {
        let w = random(2, 128, 64);
        let d = w.dequantize()?.to_vec2::<f32>()?;
        assert_eq!(d[1][70], w.scales[3] * w.codes[128 + 70] as f32 + w.offsets[3]);
        Ok(())
    }
}
