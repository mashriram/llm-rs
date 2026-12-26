//! WGSL kernels of the device executor. Every activation is f32; the KV
//! cache is f16 packed in pairs (`pack2x16float`). Each kernel's uniform `P`
//! is 16 u32 words, matching the host's `Params` (field order = word order).
//! Row-parallel kernels address workgroups as `x + y * 65535` so a step's
//! row count is not capped by the per-dimension dispatch limit.

/// RMS norm over groups of `group` elements (`group` = row width, or the
/// head dim for per-head q/k norms).
pub const RMSNORM: &str = r#"
struct P { rows: u32, group: u32, eps: f32, _pad0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= p.rows) { return; }
    let base = row * p.group;
    var ss = 0.0;
    for (var j = li; j < p.group; j += 64u) { let v = x[base + j]; ss += v * v; }
    red[li] = ss;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(p.group) + p.eps);
    for (var j = li; j < p.group; j += 64u) { y[base + j] = x[base + j] * inv * w[j]; }
}
"#;

/// `sum = a + b`, `y = rmsnorm(sum) * w` (groups of `group` elements).
pub const ADD_RMSNORM: &str = r#"
struct P { rows: u32, group: u32, eps: f32, _pad0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> sum: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= p.rows) { return; }
    let base = row * p.group;
    var ss = 0.0;
    for (var j = li; j < p.group; j += 64u) {
        let v = a[base + j] + b[base + j];
        sum[base + j] = v;
        ss += v * v;
    }
    red[li] = ss;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(p.group) + p.eps);
    for (var j = li; j < p.group; j += 64u) { y[base + j] = sum[base + j] * inv * w[j]; }
}
"#;

/// `y[r, c] += bias[c]` in place.
pub const BIAS: &str = r#"
struct P { total: u32, n: u32, _pad0: u32, _pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let i = (wg.x + wg.y * nwg.x) * 256u + li;
    if (i >= p.total) { return; }
    y[i] += bias[i % p.n];
}
"#;

/// Rotary embedding. One invocation per (head row, pair). `trig` holds, per
/// token, `half` cosines then `half` sines, starting at `trig_off`.
pub const ROPE: &str = r#"
struct P { rows: u32, heads: u32, hd: u32, half: u32, neox: u32, trig_off: u32, _pad0: u32, _pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> trig: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let pairs = p.hd / 2u;
    let idx = (wg.x + wg.y * nwg.x) * 256u + li;
    if (idx >= p.rows * pairs) { return; }
    let row = idx / pairs;
    let i = idx % pairs;
    let base = row * p.hd;
    if (i < p.half) {
        let tb = p.trig_off + (row / p.heads) * 2u * p.half;
        let c = trig[tb + i];
        let s = trig[tb + p.half + i];
        var i0 = base + 2u * i;
        var i1 = i0 + 1u;
        if (p.neox != 0u) {
            i0 = base + i;
            i1 = base + i + p.half;
        }
        let a = x[i0];
        let b = x[i1];
        y[i0] = a * c - b * s;
        y[i1] = a * s + b * c;
    } else {
        let e = base + 2u * i;
        y[e] = x[e];
        y[e + 1u] = x[e + 1u];
    }
}
"#;

/// Writes each token's K/V row into its sequence's page (f16 pairs).
/// `md` holds positions at `off_pos`, token->sequence at `off_seq`, and
/// `mb` page ids per sequence at `off_tab`.
pub const KV_WRITE: &str = r#"
struct P { rows: u32, w2: u32, bs: u32, mb: u32, off_pos: u32, off_seq: u32, off_tab: u32, _pad0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> md: array<u32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> kp: array<u32>;
@group(0) @binding(5) var<storage, read_write> vp: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let idx = (wg.x + wg.y * nwg.x) * 256u + li;
    if (idx >= p.rows * p.w2) { return; }
    let t = idx / p.w2;
    let e = idx % p.w2;
    let pos = md[p.off_pos + t];
    let seq = md[p.off_seq + t];
    let page = md[p.off_tab + seq * p.mb + pos / p.bs];
    let dst = (page * p.bs + pos % p.bs) * p.w2 + e;
    let src = t * 2u * p.w2 + 2u * e;
    kp[dst] = pack2x16float(vec2<f32>(k[src], k[src + 1u]));
    vp[dst] = pack2x16float(vec2<f32>(v[src], v[src + 1u]));
}
"#;

/// Causal (optionally windowed) GQA attention over the paged f16 cache; with
/// `cap` > 0 a score `s` becomes `cap * tanh(s / cap)`.
/// Workgroup (head, token); keys in tiles of 64 with an online softmax.
/// Each thread owns output dims `li + 64r` (head dim <= 256).
pub const ATTENTION: &str = r#"
struct P { rows: u32, nh: u32, nkv: u32, hd: u32, scale: f32, window: u32, bs: u32, mb: u32, off_pos: u32, off_seq: u32, off_tab: u32, cap: f32, off_tile: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> md: array<u32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kp: array<u32>;
@group(0) @binding(4) var<storage, read> vp: array<u32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
var<workgroup> qs: array<f32, 256>;
var<workgroup> sc: array<f32, 64>;
var<workgroup> slots: array<u32, 64>;
var<workgroup> wpos: u32;
var<workgroup> wseq: u32;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = wg.y;
    if (t >= p.rows) { return; }
    if (li == 0u) {
        wpos = md[p.off_pos + t];
        wseq = md[p.off_seq + t];
    }
    let pos = workgroupUniformLoad(&wpos);
    let seq = workgroupUniformLoad(&wseq);
    let kvh = h / (p.nh / p.nkv);
    let hd2 = p.hd / 2u;
    let w2 = p.nkv * hd2;
    let qb = (t * p.nh + h) * p.hd;
    for (var j = li; j < p.hd; j += 64u) { qs[j] = q[qb + j]; }
    workgroupBarrier();

    var start = 0u;
    if (p.window > 0u && pos + 1u > p.window) { start = pos + 1u - p.window; }
    var m = -1e30;
    var l = 0.0;
    var acc = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var base = start; base <= pos; base += 64u) {
        let key = base + li;
        let valid = key <= pos;
        var s = -1e30;
        var slot = 0u;
        if (valid) {
            let page = md[p.off_tab + seq * p.mb + key / p.bs];
            slot = page * p.bs + key % p.bs;
            let kb = slot * w2 + kvh * hd2;
            var d = 0.0;
            for (var i = 0u; i < hd2; i++) {
                let kv = unpack2x16float(kp[kb + i]);
                d += kv.x * qs[2u * i] + kv.y * qs[2u * i + 1u];
            }
            s = d * p.scale;
            // Clamped: some drivers overflow inside tanh.
            if (p.cap > 0.0) { s = p.cap * tanh(clamp(s / p.cap, -20.0, 20.0)); }
        }
        sc[li] = s;
        slots[li] = slot;
        workgroupBarrier();
        var tmax = -1e30;
        for (var j = 0u; j < 64u; j++) { tmax = max(tmax, sc[j]); }
        let nm = max(m, tmax);
        let alpha = exp(m - nm);
        workgroupBarrier();
        sc[li] = select(0.0, exp(s - nm), valid);
        workgroupBarrier();
        var tsum = 0.0;
        for (var r = 0u; r < 4u; r++) { acc[r] *= alpha; }
        for (var j = 0u; j < 64u; j++) {
            let pj = sc[j];
            tsum += pj;
            if (pj != 0.0) {
                let vb = slots[j] * w2 + kvh * hd2;
                for (var r = 0u; r < 4u; r++) {
                    let dim = li + 64u * r;
                    if (dim < p.hd) {
                        let vv = unpack2x16float(vp[vb + dim / 2u]);
                        acc[r] += pj * select(vv.x, vv.y, (dim & 1u) == 1u);
                    }
                }
            }
        }
        l = l * alpha + tsum;
        m = nm;
        workgroupBarrier();
    }
    for (var r = 0u; r < 4u; r++) {
        let dim = li + 64u * r;
        if (dim < p.hd) { o[qb + dim] = acc[r] / l; }
    }
}
"#;

/// Keys one step of [`attention_tiled`] loads.
const TILE_KEYS: usize = 32;

/// Workgroup memory of [`attention_tiled`].
pub fn attention_tiled_bytes(rows: usize, head_dim: usize) -> usize {
    4 * (rows * head_dim + TILE_KEYS * head_dim / 2 + rows * TILE_KEYS + 4 * rows)
}

/// The attention of [`ATTENTION`] for prompts: up to `rows` successive tokens
/// of a sequence share every key and value they load, where each token
/// alone would read its whole history from memory.
/// Workgroup (head, tile); `md` holds (first row, rows) of each tile at
/// `off_tile`. Serves head dims up to `head_dim`.
pub fn attention_tiled(rows: usize, head_dim: usize) -> String {
    let consts = format!("const QR: u32 = {rows}u;\nconst TK: u32 = {TILE_KEYS}u;\nconst HW: u32 = {}u;\n", head_dim / 2);
    consts
        + r#"
struct P { rows: u32, nh: u32, nkv: u32, hd: u32, scale: f32, window: u32, bs: u32, mb: u32, off_pos: u32, off_seq: u32, off_tab: u32, cap: f32, off_tile: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> md: array<u32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kp: array<u32>;
@group(0) @binding(4) var<storage, read> vp: array<u32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
var<workgroup> qs: array<vec2<f32>, QR * HW>;
var<workgroup> kv: array<u32, TK * HW>;
var<workgroup> sc: array<f32, QR * TK>;
var<workgroup> best: array<f32, QR>;
var<workgroup> total: array<f32, QR>;
var<workgroup> fade: array<f32, QR>;

const PAIRS: u32 = (QR * HW + 255u) / 256u;

fn first_key(pos: u32) -> u32 {
    return select(0u, pos + 1u - p.window, p.window > 0u && pos + 1u > p.window);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let row0 = md[p.off_tile + 2u * wg.y];
    let n = md[p.off_tile + 2u * wg.y + 1u];
    let pos0 = md[p.off_pos + row0];
    let tab = p.off_tab + md[p.off_seq + row0] * p.mb;
    let hw = p.hd / 2u;
    let w2 = p.nkv * hw;
    let kvo = h / (p.nh / p.nkv) * hw;
    let last = pos0 + n - 1u;
    for (var i = li; i < n * hw; i += 256u) {
        let a = ((row0 + i / hw) * p.nh + h) * p.hd + 2u * (i % hw);
        qs[i] = vec2<f32>(q[a], q[a + 1u]);
    }
    if (li < n) {
        best[li] = -1e30;
        total[li] = 0.0;
    }
    var acc: array<vec2<f32>, PAIRS>;
    workgroupBarrier();
    for (var base = first_key(pos0); base <= last; base += TK) {
        let keys = min(TK, last + 1u - base);
        for (var i = li; i < keys * hw; i += 256u) {
            let key = base + i / hw;
            kv[i] = kp[(md[tab + key / p.bs] * p.bs + key % p.bs) * w2 + kvo + i % hw];
        }
        workgroupBarrier();
        for (var i = li; i < n * TK; i += 256u) {
            let r = i / TK;
            let j = i % TK;
            let key = base + j;
            var s = -1e30;
            if (key <= pos0 + r && key >= first_key(pos0 + r)) {
                var d = 0.0;
                for (var e = 0u; e < hw; e++) { d += dot(unpack2x16float(kv[j * hw + e]), qs[r * hw + e]); }
                s = d * p.scale;
                // Clamped: some drivers overflow inside tanh.
                if (p.cap > 0.0) { s = p.cap * tanh(clamp(s / p.cap, -20.0, 20.0)); }
            }
            sc[i] = s;
        }
        workgroupBarrier();
        // Online softmax: earlier sums fade as a larger score turns up.
        if (li < n) {
            var top = best[li];
            for (var j = 0u; j < TK; j++) { top = max(top, sc[li * TK + j]); }
            let f = exp(best[li] - top);
            var sum = 0.0;
            for (var j = 0u; j < TK; j++) {
                let s = sc[li * TK + j];
                let e = select(0.0, exp(s - top), s > -1e29);
                sc[li * TK + j] = e;
                sum += e;
            }
            fade[li] = f;
            best[li] = top;
            total[li] = total[li] * f + sum;
        }
        workgroupBarrier();
        for (var i = li; i < keys * hw; i += 256u) {
            let key = base + i / hw;
            kv[i] = vp[(md[tab + key / p.bs] * p.bs + key % p.bs) * w2 + kvo + i % hw];
        }
        workgroupBarrier();
        for (var a = 0u; a < PAIRS; a++) {
            let i = li + 256u * a;
            if (i < n * hw) {
                let r = i / hw;
                var s = vec2<f32>(0.0);
                for (var j = 0u; j < keys; j++) { s += sc[r * TK + j] * unpack2x16float(kv[j * hw + i % hw]); }
                acc[a] = acc[a] * fade[r] + s;
            }
        }
        workgroupBarrier();
    }
    for (var a = 0u; a < PAIRS; a++) {
        let i = li + 256u * a;
        if (i < n * hw) {
            let r = i / hw;
            let v = acc[a] / total[r];
            let b = ((row0 + r) * p.nh + h) * p.hd + 2u * (i % hw);
            o[b] = v.x;
            o[b + 1u] = v.y;
        }
    }
}
"#
}

/// `y = act(g) * u`; act 0 = SiLU, 1 = GELU (tanh), 2 = ReLU².
pub const GATED: &str = r#"
struct P { total: u32, act: u32, _pad0: u32, _pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let i = (wg.x + wg.y * nwg.x) * 256u + li;
    if (i >= p.total) { return; }
    let x = g[i];
    var a = 0.0;
    if (p.act == 0u) {
        a = x / (1.0 + exp(-x));
    } else if (p.act == 1u) {
        // tanh's argument clamped: tanh saturates long before, and some
        // drivers' tanh overflows to NaN for large inputs.
        let c = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -15.0, 15.0);
        a = 0.5 * x * (1.0 + tanh(c));
    } else {
        let r = max(x, 0.0);
        a = r * r;
    }
    y[i] = a * u[i];
}
"#;

/// `y[s] = x[last[s]]` (row width `w`; `last` in `md` at `off_last`).
pub const GATHER_LAST: &str = r#"
struct P { total: u32, w: u32, off_last: u32, _pad0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> md: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let i = (wg.x + wg.y * nwg.x) * 256u + li;
    if (i >= p.total) { return; }
    let s = i / p.w;
    y[i] = x[md[p.off_last + s] * p.w + i % p.w];
}
"#;
