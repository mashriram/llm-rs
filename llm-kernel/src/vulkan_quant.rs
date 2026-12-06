//! WGSL matmul shaders that read GGML quantized weights in place.
//!
//! Weights live in a persistent storage buffer in their GGUF block layout
//! (no dequantized copy); shaders decode 4 elements at a time on the fly
//! (`decode4(row, chunk, quad)`, layouts as ggml's `dequantize_row_*`),
//! reading whole words. Two kernels per format:
//! - `gemv`: decode-sized batches (`m <= GEMV_MAX_M`, one pipeline per m),
//!   8 output rows per 256-thread workgroup, 32 coalesced lanes per row.
//! - `gemm`: 64x64 output tiles, K stepped by 32, A and decoded W staged
//!   k-major in workgroup memory (16 KiB, the WebGPU minimum), 4x4 outputs
//!   per thread.

use candle_core::quantized::GgmlDType;

/// Largest activation row count handled by the GEMV kernel.
pub const GEMV_MAX_M: usize = 8;

/// Weight storage formats with a WGSL decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VkWeightFormat {
    F16,
    Q8_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q4K,
    Q5K,
    Q6K,
}

impl VkWeightFormat {
    /// `(elements, bytes)` per block.
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F16 => (32, 64),
            Self::Q8_0 => (32, 34),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    /// The format storing GGML `dt` blocks verbatim, if a decoder exists.
    pub fn from_ggml(dt: GgmlDType) -> Option<Self> {
        Some(match dt {
            GgmlDType::F16 => Self::F16,
            GgmlDType::Q8_0 => Self::Q8_0,
            GgmlDType::Q4_0 => Self::Q4_0,
            GgmlDType::Q4_1 => Self::Q4_1,
            GgmlDType::Q5_0 => Self::Q5_0,
            GgmlDType::Q5_1 => Self::Q5_1,
            GgmlDType::Q4K => Self::Q4K,
            GgmlDType::Q5K => Self::Q5K,
            GgmlDType::Q6K => Self::Q6K,
            _ => return None,
        })
    }

    /// Bytes of one `[k]` weight row.
    pub fn row_bytes(self, k: usize) -> usize {
        let (e, b) = self.block();
        k / e * b
    }
}

/// WGSL decoder for `fmt`, split so per-block work is done once:
/// `prep(r, c) -> Blk` reads chunk `c`'s (32 elements of row `r`) offsets
/// and scales; `quad(blk, q) -> vec4<f32>` yields elements `4q..4q+4` of the
/// chunk (`q < 8`). Lanes decoding consecutive quads read consecutive bytes,
/// so a warp's loads coalesce. `Blk` fields: `b` byte (or word) offset, `d`
/// scale, `m` min / second scale, `e` format extra (high bits, sub-block).
fn decode_fn(fmt: VkWeightFormat) -> &'static str {
    match fmt {
        VkWeightFormat::F16 => {
            r#"
fn prep(r: u32, c: u32) -> Blk { return Blk((r * p.row_bytes + c * 64u) >> 2u, 0.0, 0.0, 0u); }
fn quad(k: Blk, q: u32) -> vec4<f32> {
    let a = unpack2x16float(w[k.b + 2u * q]);
    let b = unpack2x16float(w[k.b + 2u * q + 1u]);
    return vec4<f32>(a.x, a.y, b.x, b.y);
}"#
        }
        VkWeightFormat::Q8_0 => {
            r#"
fn prep(r: u32, c: u32) -> Blk { let b = r * p.row_bytes + c * 34u; return Blk(b, h16(b), 0.0, 0u); }
fn quad(k: Blk, q: u32) -> vec4<f32> {
    let qw = wun(k.b + 2u + q * 4u);
    return k.d * vec4<f32>(sb(qw, 0u), sb(qw, 1u), sb(qw, 2u), sb(qw, 3u));
}"#
        }
        VkWeightFormat::Q4_0 => {
            r#"
fn prep(r: u32, c: u32) -> Blk { let b = r * p.row_bytes + c * 18u; return Blk(b, h16(b), 0.0, 0u); }
fn quad(k: Blk, q: u32) -> vec4<f32> {
    let qw = wun(k.b + 2u + (q % 4u) * 4u) >> ((q / 4u) * 4u);
    return (nib4(qw) - 8.0) * k.d;
}"#
        }
        VkWeightFormat::Q4_1 => {
            r#"
fn prep(r: u32, c: u32) -> Blk {
    let b = (r * p.row_bytes + c * 20u) >> 2u;
    let dm = unpack2x16float(w[b]);
    return Blk(b, dm.x, dm.y, 0u);
}
fn quad(k: Blk, q: u32) -> vec4<f32> {
    return nib4(w[k.b + 1u + q % 4u] >> ((q / 4u) * 4u)) * k.d + k.m;
}"#
        }
        VkWeightFormat::Q5_0 => {
            r#"
fn prep(r: u32, c: u32) -> Blk { let b = r * p.row_bytes + c * 22u; return Blk(b, h16(b), 0.0, wun(b + 2u)); }
fn quad(k: Blk, q: u32) -> vec4<f32> {
    let qw = wun(k.b + 6u + (q % 4u) * 4u) >> ((q / 4u) * 4u);
    return (nib4(qw) + hi4(k.e >> (q * 4u)) - 16.0) * k.d;
}"#
        }
        VkWeightFormat::Q5_1 => {
            r#"
fn prep(r: u32, c: u32) -> Blk {
    let b = (r * p.row_bytes + c * 24u) >> 2u;
    let dm = unpack2x16float(w[b]);
    return Blk(b, dm.x, dm.y, w[b + 1u]);
}
fn quad(k: Blk, q: u32) -> vec4<f32> {
    let qw = w[k.b + 2u + q % 4u] >> ((q / 4u) * 4u);
    return (nib4(qw) + hi4(k.e >> (q * 4u))) * k.d + k.m;
}"#
        }
        VkWeightFormat::Q4K | VkWeightFormat::Q5K => {
            // Shared by Q4_K (144 B) and Q5_K (176 B): 6-bit scale/min pairs
            // per 32-element sub-block; Q5_K adds one high bit per element.
            r#"
fn scale_min(s: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(rb(s + j) & 63u), f32(rb(s + j + 4u) & 63u));
    }
    let sc = (rb(s + j + 4u) & 15u) | ((rb(s + j - 4u) >> 6u) << 4u);
    let mn = (rb(s + j + 4u) >> 4u) | ((rb(s + j) >> 6u) << 4u);
    return vec2<f32>(f32(sc), f32(mn));
}
fn prep(r: u32, c: u32) -> Blk {
    let j = c % 8u;
    let b = r * p.row_bytes + (c / 8u) * SB_BYTES;
    let dd = unpack2x16float(w[b >> 2u]);
    let sm = scale_min(b + 4u, j);
    return Blk(b, dd.x * sm.x, dd.y * sm.y, j);
}
fn quad(k: Blk, q: u32) -> vec4<f32> {
    let j = k.e;
    let qw = w[(k.b + QS_OFF + (j / 2u) * 32u + q * 4u) >> 2u] >> ((j % 2u) * 4u);
    var v = nib4(qw);
    if (HAS_QH) {
        let h = w[(k.b + 16u + q * 4u) >> 2u] >> j;
        v += vec4<f32>(f32((h & 1u) << 4u), f32(((h >> 8u) & 1u) << 4u),
                       f32(((h >> 16u) & 1u) << 4u), f32(((h >> 24u) & 1u) << 4u));
    }
    return v * k.d - k.m;
}"#
        }
        VkWeightFormat::Q6K => {
            // Two int8 scales per 32-element chunk (one per 16): d * sc0 in
            // `d`, d * sc1 in `m`.
            r#"
fn prep(r: u32, c: u32) -> Blk {
    let jj = c % 8u;
    let b = r * p.row_bytes + (c / 8u) * 210u;
    let d = h16(b + 208u);
    let s = b + 192u + (jj / 4u) * 8u + 2u * (jj % 4u);
    return Blk(b, d * i8b(s), d * i8b(s + 1u), jj);
}
fn quad(k: Blk, q: u32) -> vec4<f32> {
    let h = k.e / 4u;
    let qd = k.e % 4u;
    let lw = wun(k.b + h * 64u + (qd & 1u) * 32u + q * 4u) >> select(0u, 4u, qd >= 2u);
    let hw = wun(k.b + 128u + h * 32u + q * 4u) >> (2u * qd);
    let lo = vec4<u32>(lw & 15u, (lw >> 8u) & 15u, (lw >> 16u) & 15u, (lw >> 24u) & 15u);
    let hi = vec4<u32>(hw & 3u, (hw >> 8u) & 3u, (hw >> 16u) & 3u, (hw >> 24u) & 3u);
    return (vec4<f32>(lo | (hi << vec4<u32>(4u))) - 32.0) * select(k.d, k.m, q >= 4u);
}"#
        }
    }
}

/// Complete WGSL module (`gemv` and `gemm` entry points) for `fmt`. The
/// `gemv` entry handles exactly `M` activation rows (a pipeline-override
/// constant, so its accumulator loops have a static bound).
pub fn shader_source(fmt: VkWeightFormat) -> String {
    let consts = match fmt {
        VkWeightFormat::Q4K => "const SB_BYTES: u32 = 144u;\nconst QS_OFF: u32 = 16u;\nconst HAS_QH: bool = false;\n",
        VkWeightFormat::Q5K => "const SB_BYTES: u32 = 176u;\nconst QS_OFF: u32 = 48u;\nconst HAS_QH: bool = true;\n",
        _ => "",
    };
    format!(
        r#"
struct P {{ n: u32, k: u32, m: u32, row_bytes: u32 }}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
{consts}
// Byte, 2-aligned f16 and any-alignment u32 reads of the weight blob (the
// blob is padded by one word, so `wun`'s second load stays in bounds).
fn rb(o: u32) -> u32 {{ return (w[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }}
fn h16(o: u32) -> f32 {{ return unpack2x16float(w[o >> 2u] >> ((o & 2u) * 8u)).x; }}
fn wun(o: u32) -> u32 {{
    let i = o >> 2u;
    let s = (o & 3u) * 8u;
    return select((w[i] >> s) | (w[i + 1u] << (32u - s)), w[i], s == 0u);
}}
fn sb(v: u32, i: u32) -> f32 {{ return f32(bitcast<i32>(v << (24u - 8u * i)) >> 24u); }}
fn i8b(o: u32) -> f32 {{ return f32(bitcast<i32>(rb(o) << 24u) >> 24u); }}
// Low nibbles of the 4 bytes of `v`, and bit 0..3 of `h` as a +16 high bit.
fn nib4(v: u32) -> vec4<f32> {{
    return vec4<f32>(f32(v & 15u), f32((v >> 8u) & 15u), f32((v >> 16u) & 15u), f32((v >> 24u) & 15u));
}}
fn hi4(h: u32) -> vec4<f32> {{
    return vec4<f32>(f32((h & 1u) << 4u), f32(((h >> 1u) & 1u) << 4u), f32(((h >> 2u) & 1u) << 4u), f32(((h >> 3u) & 1u) << 4u));
}}
struct Blk {{ b: u32, d: f32, m: f32, e: u32 }}
{decode}
fn decode4(r: u32, c: u32, q: u32) -> vec4<f32> {{ return quad(prep(r, c), q); }}

override M: u32 = 1u;
const GM: u32 = {gemv_max_m}u;
var<workgroup> red: array<f32, 2048>;

// 8 output rows per 256-thread workgroup, 32 lanes per row; lane l decodes
// quads 4(l % 2)..+4 of chunk l / 2 + 16i (one 16-element run: block
// scales are read once per run, 4 independent loads in flight per lane).
// Workgroup z selects activation rows 8z..8z+M (M = 8 for multi-block).
@compute @workgroup_size(256)
fn gemv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) t: u32) {{
    let lr = t / 32u;
    let lane = t % 32u;
    let r = (wg.x + wg.y * nwg.x) * 8u + lr;
    let q0 = (lane % 2u) * 4u;
    let m0 = wg.z * GM;
    let mn = min(M, p.m - m0);
    var acc: array<f32, GM>;
    if (r < p.n) {{
        let nc = p.k / 32u;
        let k4 = p.k / 4u;
        for (var c = lane / 2u; c < nc; c += 16u) {{
            let blk = prep(r, c);
            for (var qq = 0u; qq < 4u; qq++) {{
                let v = quad(blk, q0 + qq);
                let xo = m0 * k4 + c * 8u + q0 + qq;
                for (var mi = 0u; mi < M; mi++) {{
                    if (mi < mn) {{ acc[mi] += dot(v, x[xo + mi * k4]); }}
                }}
            }}
        }}
    }}
    for (var mi = 0u; mi < M; mi++) {{ red[t * GM + mi] = acc[mi]; }}
    workgroupBarrier();
    if (lane < mn && r < p.n) {{
        var s = 0.0;
        for (var i = 0u; i < 32u; i++) {{ s += red[(lr * 32u + i) * GM + lane]; }}
        y[(m0 + lane) * p.n + r] = s;
    }}
}}

// k-major tiles. gemm: As[kk * 16 + i] = activation rows 4i..4i+4 at k = kk
// (64x32 tile). gemm128 reuses the storage as [kk * 32 + i] (128x16 tile).
var<workgroup> As: array<vec4<f32>, 512>;
var<workgroup> Ws: array<vec4<f32>, 512>;

// 64x64 output tile per workgroup, K stepped by 32; thread (tr, tc) owns a
// 4x4 block. All 256 threads stage A and decode W each step.
@compute @workgroup_size(256)
fn gemm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m0 = wg.y * 64u;
    let n0 = wg.x * 64u;
    let tr = t / 16u;
    let tc = t % 16u;
    let k4 = p.k / 4u;
    var acc: array<vec4<f32>, 4>;
    let nc = p.k / 32u;
    for (var c = 0u; c < nc; c++) {{
        for (var i = 0u; i < 2u; i++) {{
            let idx = t + i * 256u;
            let row = idx / 8u;
            let q = idx % 8u;
            let mm = m0 + row;
            var av = vec4<f32>(0.0);
            if (mm < p.m) {{ av = x[mm * k4 + c * 8u + q]; }}
            let nn = n0 + row;
            var wv = vec4<f32>(0.0);
            if (nn < p.n) {{ wv = decode4(nn, c, q); }}
            for (var e = 0u; e < 4u; e++) {{
                As[(q * 4u + e) * 16u + row / 4u][row % 4u] = av[e];
                Ws[(q * 4u + e) * 16u + row / 4u][row % 4u] = wv[e];
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < 32u; kk++) {{
            let a = As[kk * 16u + tr];
            let b = Ws[kk * 16u + tc];
            acc[0] += a.x * b;
            acc[1] += a.y * b;
            acc[2] += a.z * b;
            acc[3] += a.w * b;
        }}
        workgroupBarrier();
    }}
    for (var i = 0u; i < 4u; i++) {{
        let mm = m0 + tr * 4u + i;
        if (mm >= p.m) {{ continue; }}
        for (var j = 0u; j < 4u; j++) {{
            let nn = n0 + tc * 4u + j;
            if (nn < p.n) {{ y[mm * p.n + nn] = acc[i][j]; }}
        }}
    }}
}}

// 128x128 output tile, K stepped by 16 (half a decode chunk); thread
// (tr, tc) owns rows {{4tr.., 64+4tr..}} x cols {{4tc.., 64+4tc..}} (8x8).
@compute @workgroup_size(256)
fn gemm128(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m0 = wg.y * 128u;
    let n0 = wg.x * 128u;
    let tr = t / 16u;
    let tc = t % 16u;
    let k4 = p.k / 4u;
    var acc: array<vec4<f32>, 16>;
    let ns = p.k / 16u;
    for (var st = 0u; st < ns; st++) {{
        let c = st / 2u;
        for (var i = 0u; i < 2u; i++) {{
            let idx = t + i * 256u;
            let row = idx / 4u;
            let qq = idx % 4u;
            let q = (st % 2u) * 4u + qq;
            let mm = m0 + row;
            var av = vec4<f32>(0.0);
            if (mm < p.m) {{ av = x[mm * k4 + c * 8u + q]; }}
            let nn = n0 + row;
            var wv = vec4<f32>(0.0);
            if (nn < p.n) {{ wv = decode4(nn, c, q); }}
            for (var e = 0u; e < 4u; e++) {{
                As[(qq * 4u + e) * 32u + row / 4u][row % 4u] = av[e];
                Ws[(qq * 4u + e) * 32u + row / 4u][row % 4u] = wv[e];
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {{
            let a0 = As[kk * 32u + tr];
            let a1 = As[kk * 32u + 16u + tr];
            let b0 = Ws[kk * 32u + tc];
            let b1 = Ws[kk * 32u + 16u + tc];
            acc[0] += a0.x * b0; acc[1] += a0.x * b1;
            acc[2] += a0.y * b0; acc[3] += a0.y * b1;
            acc[4] += a0.z * b0; acc[5] += a0.z * b1;
            acc[6] += a0.w * b0; acc[7] += a0.w * b1;
            acc[8] += a1.x * b0; acc[9] += a1.x * b1;
            acc[10] += a1.y * b0; acc[11] += a1.y * b1;
            acc[12] += a1.z * b0; acc[13] += a1.z * b1;
            acc[14] += a1.w * b0; acc[15] += a1.w * b1;
        }}
        workgroupBarrier();
    }}
    // Constant accumulator indices keep `acc` in registers.
    st4(m0 + 0u + tr * 4u, n0 + 0u + tc * 4u, acc[0]);
    st4(m0 + 0u + tr * 4u, n0 + 64u + tc * 4u, acc[1]);
    st4(m0 + 1u + tr * 4u, n0 + 0u + tc * 4u, acc[2]);
    st4(m0 + 1u + tr * 4u, n0 + 64u + tc * 4u, acc[3]);
    st4(m0 + 2u + tr * 4u, n0 + 0u + tc * 4u, acc[4]);
    st4(m0 + 2u + tr * 4u, n0 + 64u + tc * 4u, acc[5]);
    st4(m0 + 3u + tr * 4u, n0 + 0u + tc * 4u, acc[6]);
    st4(m0 + 3u + tr * 4u, n0 + 64u + tc * 4u, acc[7]);
    st4(m0 + 64u + tr * 4u, n0 + 0u + tc * 4u, acc[8]);
    st4(m0 + 64u + tr * 4u, n0 + 64u + tc * 4u, acc[9]);
    st4(m0 + 65u + tr * 4u, n0 + 0u + tc * 4u, acc[10]);
    st4(m0 + 65u + tr * 4u, n0 + 64u + tc * 4u, acc[11]);
    st4(m0 + 66u + tr * 4u, n0 + 0u + tc * 4u, acc[12]);
    st4(m0 + 66u + tr * 4u, n0 + 64u + tc * 4u, acc[13]);
    st4(m0 + 67u + tr * 4u, n0 + 0u + tc * 4u, acc[14]);
    st4(m0 + 67u + tr * 4u, n0 + 64u + tc * 4u, acc[15]);
}}

fn st4(mm: u32, nn: u32, v: vec4<f32>) {{
    if (mm >= p.m) {{ return; }}
    for (var j = 0u; j < 4u; j++) {{
        if (nn + j < p.n) {{ y[mm * p.n + nn + j] = v[j]; }}
    }}
}}
"#,
        decode = decode_fn(fmt),
        gemv_max_m = GEMV_MAX_M,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_sources_have_both_entry_points() {
        for fmt in [
            VkWeightFormat::F16,
            VkWeightFormat::Q8_0,
            VkWeightFormat::Q4_0,
            VkWeightFormat::Q4_1,
            VkWeightFormat::Q5_0,
            VkWeightFormat::Q5_1,
            VkWeightFormat::Q4K,
            VkWeightFormat::Q5K,
            VkWeightFormat::Q6K,
        ] {
            let s = shader_source(fmt);
            assert!(s.contains("fn gemv(") && s.contains("fn gemm(") && s.contains("fn gemm128(") && s.contains("fn prep(") && s.contains("fn quad("), "{fmt:?}");
            assert_eq!(fmt.row_bytes(256) % fmt.block().1, 0);
        }
    }
}
