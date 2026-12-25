//! Compressed paged KV cache (CUDA, NVRTC): 8 or 4 bits per value, a half or
//! about a quarter of the F16 pages, so long contexts fit on small devices.
//!
//! Two exact transforms make few bits enough without per-model settings:
//!
//! 1. **Rotated mean removed from keys.** Many models give some key channels a
//!    large constant offset (often the bias of `k_proj`). RoPE turns that
//!    constant with the position, so it looks like signal in the stored key and
//!    uses up the quantizer's range. With `mu` the per-head mean of the keys
//!    before RoPE, only `k - RoPE(mu, pos)` is stored; the kernels add the
//!    exact contribution `q . RoPE(mu, pos)` back to every score. The cos/sin
//!    of each cached position are kept once for all layers ([`Center::rope`]),
//!    so any rotary variant (scaled, partial, multi-axis) works unchanged.
//! 2. **Rows turned by an orthogonal matrix** ([`rotation`]) before rounding,
//!    which spreads what outliers remain over the whole row.
//!
//! A row (one token, one KV head) is worked on as 32-value columns, one value
//! per lane of a warp, and stored lane by lane: value `l + 32 i` is code `i` of
//! lane `l`.
//! Every 64 values share a BF16 step size; the `2^bits` levels are
//! `(code - (2^bits - 1) / 2) * step`.
//!
//! Kernels: `kv_write` stores this step's rows. `kv_expand` restores whole
//! pages for prefill, which then runs the regular flash kernel. Decode attends
//! straight from the pages with fixed shapes (CUDA-graph capturable):
//! `attn_parts` splits every sequence's pages over enough warps to fill the
//! device, even for one sequence, each warp serving all query heads that share
//! its KV head; `attn_merge` joins their partial softmaxes.

use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Device, Tensor};
use std::ops::Range;

/// Values sharing one step size.
const GROUP: usize = 64;

/// Bits per stored value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bits {
    Eight,
    Four,
}

impl Bits {
    /// Bytes of codes in a row of `head_dim` values.
    pub fn code_bytes(self, head_dim: usize) -> usize {
        match self {
            Bits::Eight => 32 * head_dim.div_ceil(32),
            Bits::Four => 32 * head_dim.div_ceil(64),
        }
    }

    /// Bytes of a whole row, step sizes included.
    pub fn row_bytes(self, head_dim: usize) -> usize {
        self.code_bytes(head_dim) + 2 * head_dim.div_ceil(GROUP)
    }
}

/// Whether [`rotation`] of this size is applied as a fast transform.
fn fast(d: usize) -> bool {
    d.is_power_of_two() && d >= 64
}

/// The rotation as the kernels read it: `[d]` scaled signs for sizes with a
/// fast transform, else the whole `[d, d]` matrix. F32.
pub fn rotation_tensor(d: usize, dev: &Device) -> Result<Tensor> {
    let r = rotation(d);
    Ok(if fast(d) {
        // Column 0 of a Hadamard matrix is all ones: it holds the signs.
        Tensor::from_vec((0..d).map(|i| r[i * d]).collect::<Vec<_>>(), d, dev)?
    } else {
        Tensor::from_vec(r, (d, d), dev)?
    })
}

/// Deterministic orthogonal `d x d` matrix (row-major): a Hadamard matrix with
/// random column signs when `d` is a power of two, otherwise an orthonormalized
/// random matrix. A row vector `x` is rotated as `x * R`.
pub fn rotation(d: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    if d.is_power_of_two() {
        let scale = 1.0 / (d as f32).sqrt();
        let signs: Vec<f32> = (0..d).map(|_| if next() >> 63 == 0 { scale } else { -scale }).collect();
        return (0..d * d)
            .map(|i| if ((i / d) & (i % d)).count_ones() % 2 == 0 { signs[i / d] } else { -signs[i / d] })
            .collect();
    }
    // Modified Gram-Schmidt over random rows.
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(d);
    while rows.len() < d {
        let mut r: Vec<f64> = (0..d).map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5).collect();
        for _ in 0..2 {
            for done in &rows {
                let dot: f64 = r.iter().zip(done).map(|(a, b)| a * b).sum();
                r.iter_mut().zip(done).for_each(|(a, b)| *a -= dot * b);
            }
        }
        let norm = r.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-6 {
            r.iter_mut().for_each(|a| *a /= norm);
            rows.push(r);
        }
    }
    rows.into_iter().flatten().map(|v| v as f32).collect()
}

/// What is subtracted from one layer's keys before they are stored.
#[derive(Clone)]
pub struct Center {
    /// Mean key per KV head before RoPE, `[n_kv, head_dim]` F32.
    pub mean: Tensor,
    /// Rotary angles of the cached slots. `None` when the layer has no RoPE:
    /// its offset is then the same for every key and drops out of the softmax.
    pub rope: Option<Angles>,
    /// Pair layout: `(d, d + rope_dim/2)` when set, `(2d, 2d + 1)` otherwise.
    pub half_split: bool,
}

/// Rotary angles of every cached slot.
///
/// Positions inside a page are normally consecutive, so the kernels turn the
/// page's first angles by `turns` instead of reading a row of `table` per
/// token, which would be more memory traffic than the keys themselves. Pages
/// marked in `uneven` (image tokens) read `table` for each row. Storing and
/// attending use the same rule, so what is subtracted is what is added back.
#[derive(Clone)]
pub struct Angles {
    /// cos and sin by slot, `[2, slots, rope_dim / 2]` in the activation dtype.
    pub table: Tensor,
    /// cos and sin of `0..PAGE` positions, `[2, PAGE, rope_dim / 2]` F32.
    pub turns: Tensor,
    /// `[blocks]` U32: non-zero for pages whose positions are not consecutive.
    pub uneven: Tensor,
}

/// Sizes a compiled module is specialized for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub dtype: DTypeKey,
    pub bits: Bits,
    pub head_dim: usize,
    pub page: usize,
    /// Query heads one warp serves (decode).
    pub group: usize,
    /// Rotary dimensions (0: no position-dependent offset).
    pub rope_dim: usize,
    pub half_split: bool,
}

/// Activation dtype of a module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DTypeKey {
    F16,
    BF16,
    F32,
}

impl TryFrom<DType> for DTypeKey {
    type Error = anyhow::Error;
    fn try_from(d: DType) -> Result<Self> {
        Ok(match d {
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
            DType::F32 => Self::F32,
            other => bail!("compressed KV kernels: unsupported activation dtype {other:?}"),
        })
    }
}

pub fn kernel_source(s: Shape) -> String {
    const BF_LOAD: &str = "return __uint_as_float(((unsigned int)(x)) << 16);";
    const BF_STORE: &str = "unsigned int u = __float_as_uint(x); u += 0x7FFFu + ((u >> 16) & 1u); return (unsigned short)(u >> 16);";
    let (ty, load, store) = match s.dtype {
        DTypeKey::BF16 => ("unsigned short", BF_LOAD, BF_STORE),
        DTypeKey::F16 => (
            "unsigned short",
            "float f; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(x)); return f;",
            "unsigned short h; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(x)); return h;",
        ),
        DTypeKey::F32 => ("float", "return x;", "return x;"),
    };
    let Shape { bits, head_dim, page, group, rope_dim, half_split, .. } = s;
    format!(
        r#"
typedef {ty} T;
#define T_BYTES {ty_bytes}
#define D {head_dim}
#define BITS {bits}
#define LEVELS (1 << BITS)
#define HB {code_bytes}
#define NR ((D + 31) / 32)
#define NG ((D + 63) / 64)
#define FAST {fast}
#define PAGE {page}
#define G {group}
#define NW 4
#define RD {rope_dim}
#define PAIRS (RD / 2)
#define NP ((PAIRS + 31) / 32)
#define IA(p) ({ia})
#define IB(p) ({ib})
__device__ __forceinline__ float ld(T x) {{ {load} }}
__device__ __forceinline__ T st(float x) {{ {store} }}
__device__ __forceinline__ float ldb(unsigned short x) {{ {BF_LOAD} }}
__device__ __forceinline__ unsigned short stb(float x) {{ {BF_STORE} }}

// A row lives in the registers of one warp: x[i] of lane l is value l + 32 i.
__device__ __forceinline__ void hadamard(float* x) {{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {{
        const float sg = (lane & o) ? -1.f : 1.f;
        #pragma unroll
        for (int i = 0; i < NR; ++i) x[i] = __shfl_xor_sync(0xffffffffu, x[i], o) + sg * x[i];
    }}
    #pragma unroll
    for (int o = 1; o < NR; o <<= 1)
        #pragma unroll
        for (int i = 0; i < NR; ++i)
            if (!(i & o)) {{ const float a = x[i], b = x[i + o]; x[i] = a + b; x[i + o] = a - b; }}
}}
#if FAST
#define SCRATCH(n)
#define TO_STORED(x, rot, n) to_stored(x, rot)
#define FROM_STORED(x, rot, n) from_stored(x, rot)
__device__ __forceinline__ void to_stored(float* x, const float* rot) {{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < NR; ++i) x[i] *= rot[lane + 32 * i];
    hadamard(x);
}}
__device__ __forceinline__ void from_stored(float* x, const float* rot) {{
    const int lane = threadIdx.x & 31;
    hadamard(x);
    #pragma unroll
    for (int i = 0; i < NR; ++i) x[i] *= rot[lane + 32 * i];
}}
#else
// Any other size: a matrix product through shared memory. Every warp of the
// block must take part.
#define SCRATCH(n) __shared__ float scratch[(n) * D];
#define TO_STORED(x, rot, n) turn(x, rot, scratch + (n) * D, 1, D)
#define FROM_STORED(x, rot, n) turn(x, rot, scratch + (n) * D, D, 1)
__device__ __forceinline__ void turn(float* x, const float* rot, float* tmp, int dv, int de) {{
    const int lane = threadIdx.x & 31;
    __syncthreads();
    for (int i = 0; i < NR; ++i) if (lane + 32 * i < D) tmp[lane + 32 * i] = x[i];
    __syncthreads();
    for (int i = 0; i < NR; ++i) {{
        const int d = lane + 32 * i;
        float v = 0.f;
        if (d < D) for (int e = 0; e < D; ++e) v += tmp[e] * rot[d * dv + e * de];
        x[i] = v;
    }}
}}
#endif

// A lane's codes of one row lie next to each other, so one load gets them all.
#define LANE_BYTES (HB / 32)
struct Codes {{ unsigned int w[(LANE_BYTES + 3) / 4]; }};
__device__ __forceinline__ Codes codes_of(const unsigned char* row) {{
    const unsigned char* p = row + (threadIdx.x & 31) * LANE_BYTES;
    Codes c;
#if LANE_BYTES % 4 == 0
    #pragma unroll
    for (int k = 0; k < LANE_BYTES / 4; ++k) c.w[k] = ((const unsigned int*)p)[k];
#elif LANE_BYTES == 2
    c.w[0] = *(const unsigned short*)p;
#else
    #pragma unroll
    for (int k = 0; k < (LANE_BYTES + 3) / 4; ++k) c.w[k] = 0;
    #pragma unroll
    for (int k = 0; k < LANE_BYTES; ++k) c.w[k / 4] |= (unsigned int)p[k] << (8 * (k % 4));
#endif
    return c;
}}

// Value i of this lane as a float in [1, 2), read from the code's bits alone:
// 1 + code / LEVELS. The value it stands for is step * LEVELS * (that - MIDDLE).
#define MIDDLE (1.f + (LEVELS - 1) * 0.5f / LEVELS)
__device__ __forceinline__ float unit(const Codes& c, int i) {{
    const int per = 32 / BITS, at = (23 - BITS) - BITS * (i % per);
    const unsigned int w = c.w[i / per];
    return __uint_as_float(0x3F800000u | ((at >= 0 ? w << at : w >> -at) & ((LEVELS - 1u) << (23 - BITS))));
}}

// LEVELS times the step size of each group of a row.
struct Steps {{ float s[NG]; }};
__device__ __forceinline__ Steps steps_of(const unsigned short* p) {{
    Steps t;
#if NG == 2
    const unsigned int w = *(const unsigned int*)p;
    t.s[0] = ldb((unsigned short)w) * LEVELS; t.s[1] = ldb((unsigned short)(w >> 16)) * LEVELS;
#else
    #pragma unroll
    for (int k = 0; k < NG; ++k) t.s[k] = ldb(p[k]) * LEVELS;
#endif
    return t;
}}

// Element d of RoPE(mu, position of slot). The angle is the page's first one
// turned by the slot's place in the page, or the slot's own in uneven pages.
__device__ __forceinline__ float rotated_mean(const float* mu, const T* rope, const float* turns, const unsigned int* uneven,
                                              long long NS, long long slot, int d) {{
#if RD > 0
    if (d < RD) {{
        const int p = {pair_of_d}, r = (int)(slot % PAGE);
        const bool own = uneven[slot / PAGE];
        const T* co = rope + (own ? slot : slot - r) * PAIRS;
        float c = ld(co[p]), s = ld(co[NS * PAIRS + p]);
        if (!own) {{
            const float c0 = c, s0 = s, tc = turns[r * PAIRS + p], ts = turns[(PAGE + r) * PAIRS + p];
            c = c0 * tc - s0 * ts; s = s0 * tc + c0 * ts;
        }}
        return d == IA(p) ? mu[IA(p)] * c - mu[IB(p)] * s : mu[IA(p)] * s + mu[IB(p)] * c;
    }}
#endif
    return mu[d];
}}

// Pair i of this lane in a sum over pairs (any split over the lanes will do;
// this one lets a lane read its pairs with one load).
#define PAIR(i) ((threadIdx.x & 31) * NP + (i))
struct Angle {{ float v[NP + 1]; }};
__device__ __forceinline__ Angle angle_of(const T* row) {{
    Angle a;
#if NP == 2 && PAIRS == 64 && T_BYTES == 2
    union {{ unsigned int u; T t[2]; }} w;
    w.u = *(const unsigned int*)(row + PAIR(0));
    a.v[0] = ld(w.t[0]); a.v[1] = ld(w.t[1]);
#else
    #pragma unroll
    for (int i = 0; i < NP; ++i) a.v[i] = PAIR(i) < PAIRS ? ld(row[PAIR(i)]) : 0.f;
#endif
    return a;
}}
// One warp per (token, KV head).
extern "C" __global__ void kv_write(const T* __restrict__ rows, const unsigned int* __restrict__ slots,
                                    unsigned char* __restrict__ pool, unsigned short* __restrict__ steps,
                                    const float* __restrict__ rot, const float* __restrict__ mean,
                                    const T* __restrict__ rope, const float* __restrict__ turns,
                                    const unsigned int* __restrict__ uneven, long long NS, int KVH, int centered) {{
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const T* r = rows + ((long long)t * KVH + h) * D;
    const long long slot = slots[t];
    const long long row = slot * KVH + h;
    SCRATCH(1)
    float x[NR];
    #pragma unroll
    for (int i = 0; i < NR; ++i) {{
        const int d = lane + 32 * i;
        x[i] = 0.f;
        if (d < D) {{
            x[i] = ld(r[d]);
            if (centered) x[i] -= rotated_mean(mean + h * D, rope, turns, uneven, NS, slot, d);
        }}
    }}
    TO_STORED(x, rot, 0);
    unsigned int code[NR];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {{
        float a = fabsf(x[2 * g]);
        if (2 * g + 1 < NR) a = fmaxf(a, fabsf(x[2 * g + 1]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const unsigned short sb = stb(a / (LEVELS / 2));
        if (lane == 0) steps[row * NG + g] = sb;
        const float s = ldb(sb), inv = s > 0.f ? 1.f / s : 0.f;
        #pragma unroll
        for (int i = 2 * g; i < 2 * g + 2 && i < NR; ++i) {{
            const int c = (int)floorf(x[i] * inv) + LEVELS / 2;
            code[i] = c < 0 ? 0 : (c > LEVELS - 1 ? LEVELS - 1 : c);
        }}
    }}
    unsigned char* p = pool + row * HB + lane * LANE_BYTES;
#if BITS == 4
    #pragma unroll
    for (int i = 0; i < NR; i += 2) p[i / 2] = (unsigned char)(code[i] | ((i + 1 < NR ? code[i + 1] : 0u) << 4));
#else
    #pragma unroll
    for (int i = 0; i < NR; ++i) p[i] = (unsigned char)code[i];
#endif
}}

// One warp per (row, KV head), for the KV heads from H0.
extern "C" __global__ void kv_expand(const unsigned char* __restrict__ pool, const unsigned short* __restrict__ steps,
                                     const unsigned int* __restrict__ src, T* __restrict__ out,
                                     const float* __restrict__ rot, const float* __restrict__ mean,
                                     const T* __restrict__ rope, const float* __restrict__ turns,
                                     const unsigned int* __restrict__ uneven, long long NS, int KVH, int centered, int H0) {{
    const int i0 = blockIdx.x, h = H0 + blockIdx.y, lane = threadIdx.x;
    const long long slot = (long long)src[i0 / PAGE] * PAGE + i0 % PAGE;
    const long long row = slot * KVH + h;
    SCRATCH(1)
    float x[NR];
    const Codes cd_row = codes_of(pool + row * HB);
    const Steps st_row = steps_of(steps + row * NG);
    #pragma unroll
    for (int i = 0; i < NR; ++i) x[i] = st_row.s[i / 2] * (unit(cd_row, i) - MIDDLE);
    FROM_STORED(x, rot, 0);
    T* o = out + ((long long)i0 * gridDim.y + blockIdx.y) * D;
    #pragma unroll
    for (int i = 0; i < NR; ++i) {{
        const int d = lane + 32 * i;
        if (d < D) {{
            if (centered) x[i] += rotated_mean(mean + h * D, rope, turns, uneven, NS, slot, d);
            o[d] = st(x[i]);
        }}
    }}
}}

// Scores sc of a page's 32 rows, whose codes and steps start at kr and sr:
// lane r ends up with row r. Partial sums of two rows meet in one exchange
// (each lane keeps the row that matches its number), so all rows are summed
// over the warp in 31 exchanges.
//
// The offset's part of a score, sum over pairs of cos * uc + sin * us, comes
// from the slots' own angles in uneven pages. In all others the angle grows by
// the same step from row to row, so each pair's term follows
// x(r + 1) = 2 cos(step) x(r) - x(r - 1): uc is x(0), us is x(-1) and twice is
// 2 cos(step). Nothing is read per row, which matters: the table's rows are
// larger than the keys.
template <bool EVEN>
__device__ __forceinline__ void page_scores(const unsigned char* kr, const unsigned short* sr, int KVH,
                                            const float (&qr)[G][NR], const float (&qc)[G][NG],
#if RD > 0
                                            float (&uc)[G][NP], float (&us)[G][NP], const float (&twice)[NP],
                                            const T* co, const T* si,
#endif
                                            float (&sc)[G]) {{
    const int lane = threadIdx.x & 31;
    float part_sum[5][G];
    for (int c8 = 0; c8 < PAGE; c8 += 8)
    #pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {{
        const int r = c8 + k8;
        #pragma unroll
        for (int g = 0; g < G; ++g) sc[g] = 0.f;
        const Codes kc = codes_of(kr + r * KVH * HB);
        const Steps kst = steps_of(sr + r * KVH * NG);
        #pragma unroll
        for (int k = 0; k < NG; ++k) {{
            const float x0 = unit(kc, 2 * k), x1 = 2 * k + 1 < NR ? unit(kc, 2 * k + 1) : 0.f;
            #pragma unroll
            for (int g = 0; g < G; ++g) {{
                float t = qr[g][2 * k] * x0 - qc[g][k];
                if (2 * k + 1 < NR) t += qr[g][2 * k + 1] * x1;
                sc[g] += kst.s[k] * t;
            }}
        }}
#if RD > 0
        if (EVEN) {{
            #pragma unroll
            for (int g = 0; g < G; ++g)
                #pragma unroll
                for (int i = 0; i < NP; ++i) {{
                    const float x = uc[g][i];
                    sc[g] += x;
                    uc[g][i] = twice[i] * x - us[g][i];
                    us[g][i] = x;
                }}
        }} else {{
            const Angle c = angle_of(co + r * PAIRS), s = angle_of(si + r * PAIRS);
            #pragma unroll
            for (int i = 0; i < NP; ++i)
                #pragma unroll
                for (int g = 0; g < G; ++g) sc[g] += c.v[i] * uc[g][i] + s.v[i] * us[g][i];
        }}
#endif
        #pragma unroll
        for (int v = 0; v < 5; ++v) {{
            if (((r >> v) & 1) == 0) {{
                #pragma unroll
                for (int g = 0; g < G; ++g) part_sum[v][g] = sc[g];
                break;
            }}
            const bool odd = (lane >> v) & 1;
            #pragma unroll
            for (int g = 0; g < G; ++g) {{
                const float mine = odd ? sc[g] : part_sum[v][g], other = odd ? part_sum[v][g] : sc[g];
                sc[g] = mine + __shfl_xor_sync(0xffffffffu, other, 1 << v);
            }}
        }}
    }}
}}

// Each warp takes every W-th page of sequence b for G query heads that share a
// KV head, and leaves (weighted sum, max, total) per head.
extern "C" __global__ void attn_parts(const T* __restrict__ q,
                                      const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
                                      const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
                                      const unsigned int* __restrict__ table, const unsigned int* __restrict__ cu_k,
                                      float* __restrict__ part, const float* __restrict__ rot,
                                      const float* __restrict__ mean, const T* __restrict__ rope,
                                      const float* __restrict__ turns, const unsigned int* __restrict__ uneven, long long NS,
                                      int H, int KVH, int maxb, float scale, int window_left, int W) {{
    const int b = blockIdx.y, lane = threadIdx.x & 31, bw = threadIdx.x >> 5;
    const int n = blockIdx.x * NW + bw, units = H / G;
    const int first = (n % units) * G, warp = n / units;
    const int kvh = first / (H / KVH);
    const int L = (int)(cu_k[b + 1] - cu_k[b]);
    int start = 0;
    if (window_left >= 0) {{ start = L - 1 - window_left; if (start < 0) start = 0; }}
    const T* qp = q + ((long long)b * H + first) * D;
    __shared__ float weight[NW][G][PAGE];
    // Values one half of the loop does not need wait here: the fewer registers
    // a warp takes, the more warps run at once to hide the memory's latency.
    __shared__ float sums[NW][G][NR][32];
    SCRATCH(NW)
    float qr[G][NR], qc[G][NG], m[G], l[G];
#if RD > 0
    __shared__ float mean_cos[NW][G][NP][32], mean_sin[NW][G][NP][32];
#endif
    #pragma unroll
    for (int g = 0; g < G; ++g) {{
        m[g] = -1e30f; l[g] = 0.f;
        #pragma unroll
        for (int i = 0; i < NR; ++i) {{
            const int d = lane + 32 * i;
            qr[g][i] = d < D ? ld(qp[g * D + d]) * scale : 0.f;
            sums[bw][g][i][lane] = 0.f;
        }}
        TO_STORED(qr[g], rot, bw);
        #pragma unroll
        for (int k = 0; k < NG; ++k) qc[g][k] = MIDDLE * (qr[g][2 * k] + (2 * k + 1 < NR ? qr[g][2 * k + 1] : 0.f));
#if RD > 0
        // q . RoPE(mean, pos) = sum over pairs of cos * mc + sin * ms.
        #pragma unroll
        for (int i = 0; i < NP; ++i) {{
            const int p = PAIR(i);
            float mc = 0.f, ms = 0.f;
            if (p < PAIRS) {{
                const float qa = ld(qp[g * D + IA(p)]) * scale, qb = ld(qp[g * D + IB(p)]) * scale;
                const float ma = mean[kvh * D + IA(p)], mb = mean[kvh * D + IB(p)];
                mc = qa * ma + qb * mb;
                ms = qb * ma - qa * mb;
            }}
            mean_cos[bw][g][i][lane] = mc; mean_sin[bw][g][i][lane] = ms;
        }}
#endif
    }}
    if (warp >= W) return;  // the last block may have warps to spare
    const unsigned int* tb = table + (long long)b * maxb;
    for (int pg = start / PAGE + warp; pg * PAGE < L; pg += W) {{
        const long long slot0 = (long long)tb[pg] * PAGE;
        const unsigned char* kr = kp + (slot0 * KVH + kvh) * HB;
        const unsigned short* sr = ks + (slot0 * KVH + kvh) * NG;
        float sc[G];
#if RD > 0
        const bool own = uneven[tb[pg]];
        const T* co = rope + slot0 * PAIRS;
        const T* si = co + NS * PAIRS;
        float uc[G][NP], us[G][NP], twice[NP];
        #pragma unroll
        for (int i = 0; i < NP; ++i) {{
            const int p = PAIR(i);
            const bool in = p < PAIRS;
            const float c0 = in ? ld(co[p]) : 0.f, s0 = in ? ld(si[p]) : 0.f;
            const float c1 = in ? turns[PAIRS + p] : 0.f, s1 = in ? turns[(PAGE + 1) * PAIRS + p] : 0.f;
            twice[i] = 2.f * c1;
            #pragma unroll
            for (int g = 0; g < G; ++g) {{
                const float mc = mean_cos[bw][g][i][lane], ms = mean_sin[bw][g][i][lane];
                const float x = c0 * mc + s0 * ms, y = c0 * ms - s0 * mc;
                uc[g][i] = own ? mc : x;
                us[g][i] = own ? ms : x * c1 - y * s1;
            }}
        }}
#endif
#if RD > 0
        if (own) page_scores<false>(kr, sr, KVH, qr, qc, uc, us, twice, co, si, sc);
        else page_scores<true>(kr, sr, KVH, qr, qc, uc, us, twice, co, si, sc);
#else
        page_scores<true>(kr, sr, KVH, qr, qc, sc);
#endif
        const int j = pg * PAGE + lane;
        const bool live = j >= start && j < L;
        float acc[G][NR];
        #pragma unroll
        for (int g = 0; g < G; ++g) {{
            float top = live ? sc[g] : -1e30f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
            const float mn = fmaxf(m[g], top), corr = __expf(m[g] - mn);
            const float p = live ? __expf(sc[g] - mn) : 0.f;
            weight[bw][g][lane] = p;
            l[g] = l[g] * corr + p;  // this lane's share of the total
            m[g] = mn;
            #pragma unroll
            for (int i = 0; i < NR; ++i) acc[g][i] = sums[bw][g][i][lane] * corr;
        }}
        __syncwarp();
        for (int c8 = 0; c8 < PAGE; c8 += 8)
        #pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {{
            const int r = c8 + k8;
            const long long row = (slot0 + r) * KVH + kvh;
            const Codes vc = codes_of(vp + row * HB);
            const Steps vst = steps_of(vs + row * NG);
            float w[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) w[g] = weight[bw][g][r];
            #pragma unroll
            for (int i = 0; i < NR; ++i) {{
                const float v = vst.s[i / 2] * (unit(vc, i) - MIDDLE);
                #pragma unroll
                for (int g = 0; g < G; ++g) acc[g][i] += w[g] * v;
            }}
        }}
        #pragma unroll
        for (int g = 0; g < G; ++g)
            #pragma unroll
            for (int i = 0; i < NR; ++i) sums[bw][g][i][lane] = acc[g][i];
        __syncwarp();
    }}
    #pragma unroll
    for (int g = 0; g < G; ++g) {{
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) l[g] += __shfl_xor_sync(0xffffffffu, l[g], o);
        float* o = part + (((long long)b * H + first + g) * W + warp) * (32 * NR + 2);
        #pragma unroll
        for (int i = 0; i < NR; ++i) o[lane + 32 * i] = sums[bw][g][i][lane];
        if (lane == 0) {{ o[32 * NR] = m[g]; o[32 * NR + 1] = l[g]; }}
    }}
}}

// One warp per (sequence, query head) joins its W parts.
extern "C" __global__ void attn_merge(const float* __restrict__ part, T* __restrict__ out,
                                      const float* __restrict__ rot, int H, int W) {{
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const float* p = part + ((long long)b * H + h) * W * (32 * NR + 2);
    SCRATCH(1)
    float x[NR], m = -1e30f, l = 0.f;
    #pragma unroll
    for (int i = 0; i < NR; ++i) x[i] = 0.f;
    for (int w = 0; w < W; ++w, p += 32 * NR + 2) {{
        const float pm = p[32 * NR], mn = fmaxf(m, pm);
        const float corr = __expf(m - mn), wt = __expf(pm - mn);
        l = l * corr + p[32 * NR + 1] * wt;
        #pragma unroll
        for (int i = 0; i < NR; ++i) x[i] = x[i] * corr + p[lane + 32 * i] * wt;
        m = mn;
    }}
    const float inv = l > 0.f ? 1.f / l : 0.f;
    #pragma unroll
    for (int i = 0; i < NR; ++i) x[i] *= inv;
    FROM_STORED(x, rot, 0);
    T* o = out + ((long long)b * H + h) * D;
    #pragma unroll
    for (int i = 0; i < NR; ++i) if (lane + 32 * i < D) o[lane + 32 * i] = st(x[i]);
}}
"#,
        bits = match bits {
            Bits::Eight => 8,
            Bits::Four => 4,
        },
        ty_bytes = if s.dtype == DTypeKey::F32 { 4 } else { 2 },
        code_bytes = bits.code_bytes(head_dim),
        fast = fast(head_dim) as u8,
        ia = if half_split { "p" } else { "2 * (p)" },
        ib = if half_split { "(p) + PAIRS" } else { "2 * (p) + 1" },
        pair_of_d = if half_split { "d < PAIRS ? d : d - PAIRS" } else { "d / 2" },
    )
}

/// One layer's compressed K or V pages.
#[derive(Clone)]
pub struct Pages {
    bits: Bits,
    head_dim: usize,
    /// `[blocks, PAGE, n_kv, code bytes]` U8.
    codes: Tensor,
    /// `[blocks, PAGE, n_kv, groups]` BF16.
    steps: Tensor,
}

impl Pages {
    pub fn zeros(blocks: usize, page: usize, n_kv: usize, head_dim: usize, bits: Bits, dev: &Device) -> Result<Self> {
        Ok(Self {
            bits,
            head_dim,
            codes: Tensor::zeros((blocks, page, n_kv, bits.code_bytes(head_dim)), DType::U8, dev)?,
            steps: Tensor::zeros((blocks, page, n_kv, head_dim.div_ceil(GROUP)), DType::BF16, dev)?,
        })
    }

    pub fn n_kv(&self) -> Result<usize> {
        Ok(self.codes.dim(2)?)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn copy_from(&self, old: &Pages) -> Result<()> {
        self.codes.slice_set(&old.codes, 0, 0)?;
        self.steps.slice_set(&old.steps, 0, 0)?;
        Ok(())
    }

    /// `(blocks, page, n_kv, head_dim)`, checked against the kernels' layout.
    fn dims(&self) -> Result<(usize, usize, usize, usize)> {
        let (blocks, page, kvh, hb) = self.codes.dims4()?;
        let hd = self.head_dim;
        if self.codes.dtype() != DType::U8 || self.steps.dtype() != DType::BF16 {
            bail!("compressed KV pages: dtypes {:?}/{:?}, expected U8/BF16", self.codes.dtype(), self.steps.dtype());
        }
        if self.steps.dims() != [blocks, page, kvh, hd.div_ceil(GROUP)] || hb != self.bits.code_bytes(hd) || !self.codes.is_contiguous() || !self.steps.is_contiguous() {
            bail!("compressed KV pages: step sizes {:?} do not match codes {:?}", self.steps.dims(), self.codes.dims());
        }
        Ok((blocks, page, kvh, hd))
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};

    /// Warps a decode launch should reach so that one long sequence fills the
    /// device.
    const ENOUGH_WARPS: usize = 1536;
    /// Warps per block of `attn_parts`.
    const WARPS: usize = 4;

    fn view<'a, U: candle_core::cuda_backend::CudaDType>(s: &'a candle_core::Storage, l: &candle_core::Layout) -> Result<CudaView<'a, U>> {
        let candle_core::Storage::Cuda(cs) = s else { bail!("expected CUDA storage") };
        Ok(cs.as_cuda_slice::<U>()?.slice(l.start_offset()..))
    }

    fn cuda_dev(t: &Tensor) -> Result<candle_core::CudaDevice> {
        match t.device() {
            Device::Cuda(d) => Ok(d.clone()),
            _ => bail!("compressed KV kernels require a CUDA tensor"),
        }
    }

    /// Activation-dtype dispatch: `$a` names tensors viewed as the activation type.
    macro_rules! act_views {
        ($dt:expr, [$($a:ident),*], $body:expr) => {{
            $( let $a = $a.storage_and_layout(); )*
            match $dt {
                DType::BF16 => { $( let $a = view::<half::bf16>(&$a.0, $a.1)?; )* $body }
                DType::F16 => { $( let $a = view::<half::f16>(&$a.0, $a.1)?; )* $body }
                DType::F32 => { $( let $a = view::<f32>(&$a.0, $a.1)?; )* $body }
                other => bail!("compressed KV kernels: unsupported activation dtype {other:?}"),
            }
        }};
    }

    fn module(s: Shape) -> Result<(String, String)> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static P: OnceLock<Mutex<HashMap<Shape, String>>> = OnceLock::new();
        let name = format!("llm_kvpages_{:?}_{:?}_{}_{}_{}_{}_{}", s.dtype, s.bits, s.head_dim, s.page, s.group, s.rope_dim, s.half_split);
        let mut c = P.get_or_init(Default::default).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        if let Some(p) = c.get(&s) {
            return Ok((name, p.clone()));
        }
        let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(kernel_source(s))
            .map_err(|e| anyhow!("NVRTC compile of {name} failed: {e:?}"))?
            .to_src();
        c.insert(s, p.clone());
        Ok((name, p))
    }

    /// The offset a kernel applies: the tensors it reads and their sizes.
    struct Offset {
        mean: Tensor,
        rope: Tensor,
        turns: Tensor,
        uneven: Tensor,
        slots: i64,
        rope_dim: usize,
        half_split: bool,
    }

    /// Checks `center` against the pages. Pointers a kernel does not read
    /// without one still need a valid buffer.
    fn center_args(center: Option<&Center>, rot: &Tensor, dt: DType, page: usize, slots: usize, kvh: usize, hd: usize) -> Result<Offset> {
        if rot.elem_count() != if fast(hd) { hd } else { hd * hd } || rot.dtype() != DType::F32 || !rot.is_contiguous() {
            bail!("compressed KV: rotation {:?} {:?} for rows of {hd} values", rot.dims(), rot.dtype());
        }
        let without = |mean: &Tensor| -> Result<Offset> {
            let (t, u) = (Tensor::zeros((2, 1, 1), dt, rot.device())?, Tensor::zeros(1, DType::U32, rot.device())?);
            Ok(Offset { mean: mean.clone(), rope: t, turns: rot.clone(), uneven: u, slots: 0, rope_dim: 0, half_split: false })
        };
        let Some(c) = center else { return without(rot) };
        if c.mean.dims() != [kvh, hd] || c.mean.dtype() != DType::F32 || !c.mean.is_contiguous() {
            bail!("compressed KV: key mean {:?} {:?}, expected [{kvh}, {hd}] F32", c.mean.dims(), c.mean.dtype());
        }
        let Some(Angles { table: rope, turns, uneven }) = &c.rope else { return without(&c.mean) };
        let (two, n, pairs) = rope.dims3()?;
        if turns.dims() != [2, page, pairs] || turns.dtype() != DType::F32 || !turns.is_contiguous() {
            bail!("compressed KV: page turns {:?} {:?}, expected [2, {page}, {pairs}] F32", turns.dims(), turns.dtype());
        }
        if uneven.dims() != [n / page] || uneven.dtype() != DType::U32 || !uneven.is_contiguous() {
            bail!("compressed KV: page marks {:?} {:?} for {n} slots", uneven.dims(), uneven.dtype());
        }
        if two != 2 || n < slots || 2 * pairs > hd || rope.dtype() != dt || !rope.is_contiguous() {
            bail!("compressed KV: cos/sin table {:?} {:?} for {slots} slots of {hd} values", rope.dims(), rope.dtype());
        }
        Ok(Offset { mean: c.mean.clone(), rope: rope.clone(), turns: turns.clone(), uneven: uneven.clone(), slots: n as i64, rope_dim: 2 * pairs, half_split: c.half_split })
    }

    pub(super) fn write(pages: &Pages, slots: &Tensor, rows: &Tensor, rot: &Tensor, center: Option<&Center>) -> Result<()> {
        let cd = cuda_dev(rows)?;
        let (blocks, page, kvh, hd) = pages.dims()?;
        let tokens = slots.dim(0)?;
        if tokens == 0 {
            return Ok(());
        }
        if rows.dims() != [tokens, kvh * hd] || slots.dtype() != DType::U32 || !slots.is_contiguous() {
            bail!("kv_write: rows {:?} / {tokens} u32 slots, expected rows [{tokens}, {}]", rows.dims(), kvh * hd);
        }
        let rows = rows.contiguous()?;
        let dt = rows.dtype();
        let Offset { mean, rope, turns, uneven, slots: ns, rope_dim, half_split } = center_args(center, rot, dt, page, blocks * page, kvh, hd)?;
        let (name, p) = module(Shape { dtype: dt.try_into()?, bits: pages.bits, head_dim: hd, page, group: 1, rope_dim, half_split })?;
        let func = cd.get_or_load_custom_func("kv_write", &name, &p).map_err(|e| anyhow!("kv_write of {name}: {e}"))?;
        let cfg = LaunchConfig { grid_dim: (tokens as u32, kvh as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let (kvhi, centered) = (kvh as i32, center.is_some() as i32);
        let g = (pages.codes.storage_and_layout(), pages.steps.storage_and_layout(), slots.storage_and_layout(),
            rot.storage_and_layout(), mean.storage_and_layout());
        let (cv, sv, slv) = (view::<u8>(&g.0 .0, g.0 .1)?, view::<half::bf16>(&g.1 .0, g.1 .1)?, view::<u32>(&g.2 .0, g.2 .1)?);
        let (rv, mv) = (view::<f32>(&g.3 .0, g.3 .1)?, view::<f32>(&g.4 .0, g.4 .1)?);
        let (rr, pv) = (&rows, &rope);
        let us = uneven.storage_and_layout();
        let uv = view::<u32>(&us.0, us.1)?;
        let ts = turns.storage_and_layout();
        let tn = view::<f32>(&ts.0, ts.1)?;
        act_views!(dt, [rr, pv], {
            let mut b = func.builder();
            b.arg(&rr).arg(&slv).arg(&cv).arg(&sv).arg(&rv).arg(&mv).arg(&pv).arg(&tn).arg(&uv).arg(&ns).arg(&kvhi).arg(&centered);
            // SAFETY: args match `kv_write`; shapes were checked above and every
            // slot is < blocks*page (scheduler-owned blocks inside the pool).
            unsafe { b.launch(cfg) }.map_err(|e| anyhow!("kv_write launch: {e:?}"))?;
        });
        Ok(())
    }

    pub(super) fn expand(pages: &Pages, src: &Tensor, heads: Range<usize>, dtype: DType, rot: &Tensor, center: Option<&Center>) -> Result<Tensor> {
        let cd = cuda_dev(rot)?;
        let (blocks, page, kvh, hd) = pages.dims()?;
        let n = src.dim(0)?;
        if src.rank() != 1 || src.dtype() != DType::U32 || !src.is_contiguous() {
            bail!("kv_expand: src must be a contiguous [n] u32 block list");
        }
        let Offset { mean, rope, turns, uneven, slots: ns, rope_dim, half_split } = center_args(center, rot, dtype, page, blocks * page, kvh, hd)?;
        let (h0, nh) = (heads.start as i32, heads.len());
        if heads.end > kvh {
            bail!("kv_expand: KV heads {heads:?} of {kvh}");
        }
        let out = Tensor::zeros((n, page, nh, hd), dtype, rot.device())?;
        if n == 0 || nh == 0 {
            return Ok(out);
        }
        let (name, p) = module(Shape { dtype: dtype.try_into()?, bits: pages.bits, head_dim: hd, page, group: 1, rope_dim, half_split })?;
        let func = cd.get_or_load_custom_func("kv_expand", &name, &p).map_err(|e| anyhow!("kv_expand of {name}: {e}"))?;
        let cfg = LaunchConfig { grid_dim: ((n * page) as u32, nh as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let (kvhi, centered) = (kvh as i32, center.is_some() as i32);
        let g = (pages.codes.storage_and_layout(), pages.steps.storage_and_layout(), src.storage_and_layout(),
            rot.storage_and_layout(), mean.storage_and_layout());
        let (cv, sv, srv) = (view::<u8>(&g.0 .0, g.0 .1)?, view::<half::bf16>(&g.1 .0, g.1 .1)?, view::<u32>(&g.2 .0, g.2 .1)?);
        let (rv, mv) = (view::<f32>(&g.3 .0, g.3 .1)?, view::<f32>(&g.4 .0, g.4 .1)?);
        let (oo, pv) = (&out, &rope);
        let us = uneven.storage_and_layout();
        let uv = view::<u32>(&us.0, us.1)?;
        let ts = turns.storage_and_layout();
        let tn = view::<f32>(&ts.0, ts.1)?;
        act_views!(dtype, [oo, pv], {
            let mut b = func.builder();
            b.arg(&cv).arg(&sv).arg(&srv).arg(&oo).arg(&rv).arg(&mv).arg(&pv).arg(&tn).arg(&uv).arg(&ns).arg(&kvhi).arg(&centered).arg(&h0);
            // SAFETY: args match `kv_expand`; out holds n*page*nh*hd elements and
            // src lists n block ids of the pool.
            unsafe { b.launch(cfg) }.map_err(|e| anyhow!("kv_expand launch: {e:?}"))?;
        });
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode(
        q: &Tensor, k: &Pages, v: &Pages, table: &Tensor, cu_k: &Tensor, rot: &Tensor, center: Option<&Center>,
        scale: f32, window_left: Option<usize>,
    ) -> Result<Tensor> {
        let cd = cuda_dev(q)?;
        let (b, h, hd) = q.dims3()?;
        let (blocks, page, kvh, khd) = k.dims()?;
        if v.dims()? != (blocks, page, kvh, khd) || v.bits != k.bits {
            bail!("compressed KV decode: V pages {:?} != K pages {:?}", v.codes.dims(), k.codes.dims());
        }
        if khd != hd || kvh == 0 || h % kvh != 0 {
            bail!("compressed KV decode: q [{b},{h},{hd}] incompatible with KV pages [*, {page}, {kvh}, {khd}]");
        }
        if b == 0 {
            bail!("compressed KV decode: no sequences");
        }
        if table.rank() != 2 || table.dim(0)? != b || table.dtype() != DType::U32 {
            bail!("compressed KV decode: block table {:?} {:?}, expected [{b}, max_blocks] u32", table.dims(), table.dtype());
        }
        if cu_k.elem_count() != b + 1 || cu_k.dtype() != DType::U32 || !cu_k.is_contiguous() {
            bail!("compressed KV decode: cu_seqlens_k needs {} contiguous u32 entries, got {}", b + 1, cu_k.elem_count());
        }
        let Offset { mean, rope, turns, uneven, slots: ns, rope_dim, half_split } = center_args(center, rot, q.dtype(), page, blocks * page, kvh, hd)?;
        // Query heads one warp serves: as many of a KV head's as fit its registers.
        let per_kv = h / kvh;
        let most = (512 / hd).clamp(1, 8);
        let group = (1..=most).rev().find(|g| per_kv % g == 0).unwrap_or(1);
        let maxb = table.dim(1)?;
        if page != 32 {
            bail!("compressed KV decode: pages of {page} tokens, the kernel takes 32");
        }
        // Fixed by the shapes, so a captured graph stays valid as the
        // sequences grow: split further while there is device to fill, but
        // not below a page a warp.
        let units = h / group;
        let warps = ENOUGH_WARPS.div_ceil(b * units).min(maxb).max(1);
        let (q, table) = (q.contiguous()?, table.contiguous()?);
        let dt = q.dtype();
        let part = Tensor::zeros((b, h, warps, 32 * hd.div_ceil(32) + 2), DType::F32, q.device())?;
        let out = Tensor::zeros((b, h, hd), dt, q.device())?;
        let (name, p) = module(Shape { dtype: dt.try_into()?, bits: k.bits, head_dim: hd, page, group, rope_dim, half_split })?;
        let parts = cd.get_or_load_custom_func("attn_parts", &name, &p).map_err(|e| anyhow!("attn_parts of {name}: {e}"))?;
        let merge = cd.get_or_load_custom_func("attn_merge", &name, &p).map_err(|e| anyhow!("attn_merge of {name}: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: ((units * warps).div_ceil(WARPS) as u32, b as u32, 1),
            block_dim: (32 * WARPS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let merge_cfg = LaunchConfig { grid_dim: (h as u32, b as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let (hi, kvhi, maxbi, wi) = (h as i32, kvh as i32, maxb as i32, warps as i32);
        let wl: i32 = window_left.map(|w| w.min(i32::MAX as usize) as i32).unwrap_or(-1);
        let g = (k.codes.storage_and_layout(), k.steps.storage_and_layout(), v.codes.storage_and_layout(), v.steps.storage_and_layout());
        let i = (table.storage_and_layout(), cu_k.storage_and_layout());
        let f = (rot.storage_and_layout(), mean.storage_and_layout(), part.storage_and_layout());
        let (kc, ks) = (view::<u8>(&g.0 .0, g.0 .1)?, view::<half::bf16>(&g.1 .0, g.1 .1)?);
        let (vc, vs) = (view::<u8>(&g.2 .0, g.2 .1)?, view::<half::bf16>(&g.3 .0, g.3 .1)?);
        let (tv, cv) = (view::<u32>(&i.0 .0, i.0 .1)?, view::<u32>(&i.1 .0, i.1 .1)?);
        let (rv, mv, av) = (view::<f32>(&f.0 .0, f.0 .1)?, view::<f32>(&f.1 .0, f.1 .1)?, view::<f32>(&f.2 .0, f.2 .1)?);
        let (qq, oo, pv) = (&q, &out, &rope);
        let us = uneven.storage_and_layout();
        let uv = view::<u32>(&us.0, us.1)?;
        let ts = turns.storage_and_layout();
        let tn = view::<f32>(&ts.0, ts.1)?;
        act_views!(dt, [qq, oo, pv], {
            let mut l = parts.builder();
            l.arg(&qq).arg(&kc).arg(&ks).arg(&vc).arg(&vs).arg(&tv).arg(&cv).arg(&av).arg(&rv).arg(&mv).arg(&pv).arg(&tn).arg(&uv).arg(&ns)
                .arg(&hi).arg(&kvhi).arg(&maxbi).arg(&scale).arg(&wl).arg(&wi);
            // SAFETY: args match `attn_parts`; q is [b,h,hd] contiguous, table is
            // [b,maxb] with every referenced block inside the pools, cu_k has b+1
            // entries, `group` divides the query heads of each KV head, and part
            // holds one row per (sequence, head, warp).
            unsafe { l.launch(cfg) }.map_err(|e| anyhow!("attn_parts launch: {e:?}"))?;
            let mut l = merge.builder();
            l.arg(&av).arg(&oo).arg(&rv).arg(&hi).arg(&wi);
            // SAFETY: args match `attn_merge`; part as written above, out is [b,h,hd].
            unsafe { l.launch(merge_cfg) }.map_err(|e| anyhow!("attn_merge launch: {e:?}"))?;
        });
        Ok(out)
    }
}

#[cfg(not(feature = "cuda"))]
fn needs_cuda<T>() -> Result<T> {
    Err(anyhow!("compressed paged KV requires the `cuda` feature"))
}

/// Store `rows` (`[tokens, n_kv * head_dim]`, after RoPE) at `slots`.
/// `rot`: [`rotation_tensor`]. `center`: keys only.
pub fn write(pages: &Pages, slots: &Tensor, rows: &Tensor, rot: &Tensor, center: Option<&Center>) -> Result<()> {
    #[cfg(feature = "cuda")]
    return cuda::write(pages, slots, rows, rot, center);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (pages.dims()?, slots, rows, rot, center);
        needs_cuda()
    }
}

/// KV heads `heads` of the pages in `src` (`[n]` u32) as `[n, PAGE, heads, head_dim]`, back in the
/// basis (and with the offset) the rows were written from.
pub fn expand(pages: &Pages, src: &Tensor, heads: Range<usize>, dtype: DType, rot: &Tensor, center: Option<&Center>) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    return cuda::expand(pages, src, heads, dtype, rot, center);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (pages.dims()?, src, heads, dtype, rot, center);
        needs_cuda()
    }
}

/// Decode attention, one query token per sequence. `q`: `[batch, heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    q: &Tensor, k: &Pages, v: &Pages, block_table: &Tensor, cu_seqlens_k: &Tensor, rot: &Tensor, center: Option<&Center>,
    softmax_scale: f32, window_left: Option<usize>,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    return cuda::decode(q, k, v, block_table, cu_seqlens_k, rot, center, softmax_scale, window_left);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k.dims()?, v, block_table, cu_seqlens_k, rot, center, softmax_scale, window_left);
        needs_cuda()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_is_orthogonal_for_any_size() {
        for d in [2usize, 48, 64, 96, 128] {
            let r = rotation(d);
            for i in 0..d {
                for j in 0..d {
                    let dot: f32 = (0..d).map(|k| r[i * d + k] * r[j * d + k]).sum();
                    assert!((dot - (i == j) as u8 as f32).abs() < 1e-4, "d {d} rows {i},{j}: {dot}");
                }
            }
        }
    }

    #[test]
    fn rows_take_a_half_or_about_a_quarter_of_f16() {
        assert_eq!(Bits::Eight.row_bytes(128), 132);
        assert_eq!(Bits::Four.row_bytes(128), 68);
    }

    /// Keys with a large rotary offset, stored and attended, against the exact
    /// float product, over head sizes, GQA ratios, windows and pair layouts.
    #[cfg(feature = "cuda")]
    #[test]
    fn stored_rows_attend_like_the_float_ones() -> Result<()> {
        use candle_core::D;
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        const UNEVEN: u32 = 5;
        let freq = |p: usize, pairs: usize| 1000f32.powf(-(p as f32) / pairs as f32);
        let page = 32usize;
        let shapes =
            [(128, 128, 2, 8, true), (64, 64, 1, 8, false), (96, 48, 3, 3, true), (256, 256, 1, 2, false), (48, 0, 2, 10, true)];
        for (bits, (hd, rope_dim, kvh, h, half_split)) in shapes.into_iter().flat_map(|s| [(Bits::Four, s), (Bits::Eight, s)]) {
            let rot = rotation_tensor(hd, &dev)?;
            let (nb, lens) = (8usize, [5usize, 70]);
            let tables: [Vec<u32>; 2] = [vec![3], vec![0, 5, 6]];
            let pairs = rope_dim / 2;
            let mut table_cs = vec![0f32; nb * page * rope_dim];
            for (s, &len) in lens.iter().enumerate() {
                for t in 0..len {
                    let slot = tables[s][t / page] as usize * page + t % page;
                    for p in 0..pairs {
                        // One page holds image-like positions.
                        let at = if tables[s][t / page] == UNEVEN { (t * t % 23) as f32 } else { t as f32 };
                        let a = at * freq(p, pairs);
                        table_cs[slot * pairs + p] = a.cos();
                        table_cs[(nb * page + slot) * pairs + p] = a.sin();
                    }
                }
            }
            let mean_host: Vec<f32> = (0..kvh * hd).map(|i| if i % 7 == 0 { 40.0 } else { 0.1 }).collect();
            let center = Center {
                mean: Tensor::from_vec(mean_host.clone(), (kvh, hd), &dev)?,
                rope: if rope_dim > 0 {
                    let turn = |f: fn(f32) -> f32| (0..page * pairs).map(move |i| f((i / pairs) as f32 * freq(i % pairs, pairs)));
                    Some(Angles {
                        table: Tensor::from_vec(table_cs.clone(), (2, nb * page, pairs), &dev)?,
                        turns: Tensor::from_vec(turn(f32::cos).chain(turn(f32::sin)).collect::<Vec<_>>(), (2, page, pairs), &dev)?,
                        uneven: Tensor::from_vec((0..nb as u32).map(|b| (b == UNEVEN) as u32).collect::<Vec<_>>(), nb, &dev)?,
                    })
                } else {
                    None
                },
                half_split,
            };
            // RoPE(mean) per slot, on the host.
            let offset = |slot: usize| -> Vec<f32> {
                let mut o = mean_host.clone();
                for k in 0..kvh {
                    for p in 0..pairs {
                        let (a, b) = if half_split { (p, p + pairs) } else { (2 * p, 2 * p + 1) };
                        let (c, s) = (table_cs[slot * pairs + p], table_cs[(nb * page + slot) * pairs + p]);
                        let (ma, mb) = (mean_host[k * hd + a], mean_host[k * hd + b]);
                        o[k * hd + a] = ma * c - mb * s;
                        o[k * hd + b] = ma * s + mb * c;
                    }
                }
                o
            };
            let (kp, vp) = (Pages::zeros(nb, page, kvh, hd, bits, &dev)?, Pages::zeros(nb, page, kvh, hd, bits, &dev)?);
            for (s, &len) in lens.iter().enumerate() {
                let slots: Vec<u32> = (0..len).map(|t| tables[s][t / page] * page as u32 + (t % page) as u32).collect();
                let off: Vec<f32> = slots.iter().flat_map(|&sl| offset(sl as usize)).collect();
                let k = (Tensor::randn(0f32, 1f32, (len, kvh * hd), &dev)? + Tensor::from_vec(off, (len, kvh * hd), &dev)?)?;
                let v = Tensor::randn(0f32, 1f32, (len, kvh * hd), &dev)?;
                let slots = Tensor::from_vec(slots, len, &dev)?;
                write(&kp, &slots, &k, &rot, Some(&center))?;
                write(&vp, &slots, &v, &rot, None)?;
                // Rounding error of a unit-variance row.
                let most = if bits == Bits::Four { 0.14 } else { 0.012 };
                let pages = Tensor::from_vec(tables[s].clone(), tables[s].len(), &dev)?;
                for (pages_of, want, c) in [(&kp, &k, Some(&center)), (&vp, &v, None)] {
                    let got = expand(pages_of, &pages, 0..kvh, DType::F32, &rot, c)?.reshape(((), kvh * hd))?.narrow(0, 0, len)?;
                    let rms = (got - want)?.sqr()?.mean_all()?.to_scalar::<f32>()?.sqrt();
                    assert!(rms < most, "{bits:?} hd {hd}: stored rows differ by {rms} rms");
                }
            }
            // The decode kernel must equal exact attention over the expanded pages.
            let q = Tensor::randn(0f32, 0.3f32, (2, h, hd), &dev)?;
            let mut table = vec![0u32; 6];
            for (s, t) in tables.iter().enumerate() {
                table[s * 3..s * 3 + t.len()].copy_from_slice(t);
            }
            let table = Tensor::from_vec(table, (2, 3), &dev)?;
            let cu = Tensor::new(&[0u32, 5, 75], &dev)?;
            let scale = 1.0 / (hd as f32).sqrt();
            for window in [None, Some(16usize)] {
                let out = decode(&q, &kp, &vp, &table, &cu, &rot, Some(&center), scale, window)?;
                for (s, &len) in lens.iter().enumerate() {
                    let pages = Tensor::from_vec(tables[s].clone(), tables[s].len(), &dev)?;
                    let st = window.map(|w| len.saturating_sub(w + 1)).unwrap_or(0);
                    let rows = |p: &Pages, c| -> Result<Tensor> {
                        Ok(expand(p, &pages, 0..kvh, DType::F32, &rot, c)?.reshape(((), kvh, hd))?.narrow(0, st, len - st)?)
                    };
                    let (k, v) = (rows(&kp, Some(&center))?, rows(&vp, None)?);
                    for hh in 0..h {
                        let kh = hh / (h / kvh);
                        let qv = q.get(s)?.get(hh)?.reshape((hd, 1))?.contiguous()?;
                        let kk = k.narrow(1, kh, 1)?.squeeze(1)?.contiguous()?;
                        let vv = v.narrow(1, kh, 1)?.squeeze(1)?.contiguous()?;
                        let sc = (kk.matmul(&qv)?.squeeze(1)? * scale as f64)?;
                        let want = candle_nn::ops::softmax(&sc, D::Minus1)?.unsqueeze(0)?.matmul(&vv)?.squeeze(0)?;
                        let err = (want - out.get(s)?.get(hh)?)?.abs()?.max(0)?.to_scalar::<f32>()?;
                        assert!(err < 2e-3, "{bits:?} hd {hd} seq {s} head {hh} window {window:?}: max err {err}");
                    }
                }
            }
        }
        Ok(())
    }

    /// Time of one layer's decode attention over a long history:
    /// `cargo test --release --features cuda -p llm-kernel decode_speed -- --ignored --nocapture`
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "a measurement, not a check"]
    fn decode_speed() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        let (hd, h, kvh, page) = (128usize, 32usize, 8usize, 32usize);
        for (bits, tokens) in [(Bits::Four, 2048usize), (Bits::Four, 129_024), (Bits::Eight, 129_024)] {
            let blocks = tokens / page;
            let rot = rotation_tensor(hd, &dev)?;
            let pages = || Pages::zeros(blocks, page, kvh, hd, bits, &dev);
            let (k, v) = (pages()?, pages()?);
            let center = Center {
                mean: Tensor::zeros((kvh, hd), DType::F32, &dev)?,
                rope: Some(Angles {
                    table: Tensor::zeros((2, blocks * page, hd / 2), DType::BF16, &dev)?,
                    turns: Tensor::zeros((2, page, hd / 2), DType::F32, &dev)?,
                    uneven: Tensor::zeros(blocks, DType::U32, &dev)?,
                }),
                half_split: true,
            };
            let q = Tensor::randn(0f32, 1f32, (1, h, hd), &dev)?.to_dtype(DType::BF16)?;
            let table = Tensor::arange(0u32, blocks as u32, &dev)?.reshape((1, blocks))?;
            let cu = Tensor::new(&[0u32, tokens as u32], &dev)?;
            for c in [Some(&center), None] {
                let run = || decode(&q, &k, &v, &table, &cu, &rot, c, 0.1, None);
                // An idle device runs at a fraction of its clock: keep it busy
                // first, then take the best round.
                let begun = std::time::Instant::now();
                while begun.elapsed().as_secs_f64() < 1.0 {
                    run()?;
                    dev.synchronize()?;
                }
                let mut ms = f64::MAX;
                for _ in 0..10 {
                    let t = std::time::Instant::now();
                    for _ in 0..20 {
                        run()?;
                    }
                    dev.synchronize()?;
                    ms = ms.min(t.elapsed().as_secs_f64() * 50.0);
                }
                let gb = (tokens * kvh * 2 * bits.row_bytes(hd)) as f64 / 1e9;
                println!("{bits:?} {tokens} tokens, offset {}: {ms:.3} ms a layer, {:.0} GB/s of K and V", c.is_some(), gb / ms * 1e3);
            }
        }
        Ok(())
    }
}
