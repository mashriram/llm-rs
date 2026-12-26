//! Device-resident Vulkan programs against a plain CPU reference: a
//! two-layer decoder (biases, q/k norm, neox and partial interleaved RoPE,
//! GQA, a sliding window, capped scores, paged non-contiguous KV) run as prefill + decode.
#![cfg(feature = "vulkan")]

use std::collections::HashMap;
use std::sync::Arc;

use half::f16;
use llm_kernel::vulkan::resident::{DeviceOp, DeviceProgram, GateKind, ProgramSpec, Rows, StepInput, Value};
use llm_kernel::{VkWeightFormat, VulkanContext};

const D: usize = 64;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 16;
const F: usize = 96;
const V: usize = 40;
const BS: usize = 4;
const EPS: f32 = 1e-6;

/// None without a Vulkan driver; LLM_REQUIRE_VULKAN makes that a failure.
fn context() -> Option<VulkanContext> {
    let vk = VulkanContext::try_new().ok();
    assert!(vk.is_some() || std::env::var_os("LLM_REQUIRE_VULKAN").is_none(), "LLM_REQUIRE_VULKAN set but no Vulkan adapter");
    vk
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn f16_round(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| f16::from_f32(x).to_f32()).collect()
}

struct Layer {
    window: Option<usize>,
    softcap: Option<f32>,
    neox: bool,
    rot: usize,
    table: usize,
}

const LAYERS: [Layer; 2] = [
    Layer { window: None, softcap: None, neox: true, rot: HD, table: 0 },
    Layer { window: Some(3), softcap: Some(0.4), neox: false, rot: 8, table: 1 },
];

struct Model {
    mats: HashMap<String, (Vec<f32>, usize, usize)>,
    vectors: HashMap<String, Vec<f32>>,
    inv_freq: Vec<Vec<f32>>,
}

/// `limit`: most bytes of a weight in one buffer.
fn build_model(vk: &VulkanContext, rng: &mut Rng, limit: u64) -> Model {
    let mut mats = HashMap::new();
    let mut vectors = HashMap::new();
    let mut mat = |name: String, n: usize, k: usize, rng: &mut Rng| {
        let w = f16_round(&rng.vec(n * k, 1.0 / (k as f32).sqrt()));
        let bytes: Vec<u8> = w.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()).collect();
        vk.upload_weight_within(&name, VkWeightFormat::F16, &bytes, n, k, limit).unwrap();
        mats.insert(name, (w, n, k));
    };
    for l in 0..LAYERS.len() {
        mat(format!("{l}.q"), NH * HD, D, rng);
        mat(format!("{l}.k"), NKV * HD, D, rng);
        mat(format!("{l}.v"), NKV * HD, D, rng);
        mat(format!("{l}.o"), D, NH * HD, rng);
        mat(format!("{l}.gate"), F, D, rng);
        mat(format!("{l}.up"), F, D, rng);
        mat(format!("{l}.down"), D, F, rng);
        let norm = |rng: &mut Rng, n| rng.vec(n, 0.3).iter().map(|x| 1.0 + x).collect::<Vec<_>>();
        vectors.insert(format!("{l}.ln1"), norm(rng, D));
        vectors.insert(format!("{l}.ln2"), norm(rng, D));
        vectors.insert(format!("{l}.qn"), norm(rng, HD));
        vectors.insert(format!("{l}.kn"), norm(rng, HD));
        vectors.insert(format!("{l}.qb"), rng.vec(NH * HD, 0.2));
        vectors.insert(format!("{l}.kb"), rng.vec(NKV * HD, 0.2));
        vectors.insert(format!("{l}.vb"), rng.vec(NKV * HD, 0.2));
    }
    mat("lm".into(), V, D, rng);
    vectors.insert("lnf".into(), rng.vec(D, 0.3).iter().map(|x| 1.0 + x).collect());
    let inv = |rot: usize| (0..rot / 2).map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / rot as f32)).collect();
    Model { mats, vectors, inv_freq: vec![inv(LAYERS[0].rot), inv(LAYERS[1].rot)] }
}

fn spec(m: &Model) -> ProgramSpec {
    let mut values = Vec::new();
    let mut val = |width, rows| {
        values.push(Value { width, rows });
        values.len() - 1
    };
    let tok = Rows::Tokens;
    let input = val(D, tok);
    let mut ops = Vec::new();
    let mut resid = input;
    let mut normed = val(D, tok);
    ops.push(DeviceOp::RmsNorm { x: input, weight: "0.ln1".into(), eps: EPS, out: normed });
    for (l, layer) in LAYERS.iter().enumerate() {
        let (q, k, v) = (val(NH * HD, tok), val(NKV * HD, tok), val(NKV * HD, tok));
        for (x, w, b) in [(q, "q", "qb"), (k, "k", "kb"), (v, "v", "vb")] {
            ops.push(DeviceOp::MatMul { x: normed, weight: format!("{l}.{w}"), bias: Some(format!("{l}.{b}")), out: x });
        }
        let (qn, kn, qr, kr) = (val(NH * HD, tok), val(NKV * HD, tok), val(NH * HD, tok), val(NKV * HD, tok));
        ops.push(DeviceOp::RmsNorm { x: q, weight: format!("{l}.qn"), eps: EPS, out: qn });
        ops.push(DeviceOp::RmsNorm { x: k, weight: format!("{l}.kn"), eps: EPS, out: kn });
        for (x, out) in [(qn, qr), (kn, kr)] {
            ops.push(DeviceOp::Rope { x, out, head_dim: HD, rot_dim: layer.rot, neox: layer.neox, table: layer.table });
        }
        let att = val(NH * HD, tok);
        ops.push(DeviceOp::Attention {
            q: qr,
            k: kr,
            v,
            out: att,
            kv_layer: l,
            n_heads: NH,
            n_kv_heads: NKV,
            head_dim: HD,
            scale: 1.0 / (HD as f32).sqrt(),
            window: layer.window,
            softcap: layer.softcap,
        });
        let o = val(D, tok);
        ops.push(DeviceOp::MatMul { x: att, weight: format!("{l}.o"), bias: None, out: o });
        let (sum, h2) = (val(D, tok), val(D, tok));
        ops.push(DeviceOp::AddRmsNorm { a: resid, b: o, weight: format!("{l}.ln2"), eps: EPS, sum, out: h2 });
        let (g, u, a, d) = (val(F, tok), val(F, tok), val(F, tok), val(D, tok));
        ops.push(DeviceOp::MatMul { x: h2, weight: format!("{l}.gate"), bias: None, out: g });
        ops.push(DeviceOp::MatMul { x: h2, weight: format!("{l}.up"), bias: None, out: u });
        ops.push(DeviceOp::GatedAct { gate: g, up: u, act: GateKind::Silu, out: a });
        ops.push(DeviceOp::MatMul { x: a, weight: format!("{l}.down"), bias: None, out: d });
        let next_norm = if l + 1 < LAYERS.len() { format!("{}.ln1", l + 1) } else { "lnf".into() };
        let (sum2, n2) = (val(D, tok), val(D, tok));
        ops.push(DeviceOp::AddRmsNorm { a: sum, b: d, weight: next_norm, eps: EPS, sum: sum2, out: n2 });
        resid = sum2;
        normed = n2;
    }
    let last = val(D, Rows::Seqs);
    ops.push(DeviceOp::GatherLast { x: normed, out: last });
    let logits = val(V, Rows::Seqs);
    ops.push(DeviceOp::MatMul { x: last, weight: "lm".into(), bias: None, out: logits });
    ProgramSpec {
        values,
        input,
        output: logits,
        ops,
        vectors: m.vectors.clone(),
        rope_tables: m.inv_freq.clone(),
        block_size: BS,
    }
}

// ---- CPU reference: whole sequence from scratch ----

fn matmul(m: &Model, name: &str, x: &[f32], bias: Option<&str>) -> Vec<f32> {
    let (w, n, k) = &m.mats[name];
    let rows = x.len() / k;
    let mut y = vec![0.0; rows * n];
    for r in 0..rows {
        for j in 0..*n {
            let mut s = 0.0f32;
            for i in 0..*k {
                s += w[j * k + i] * x[r * k + i];
            }
            y[r * n + j] = s + bias.map_or(0.0, |b| m.vectors[b][j]);
        }
    }
    y
}

fn rmsnorm(x: &[f32], w: &[f32]) -> Vec<f32> {
    x.chunks(w.len())
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + EPS).sqrt();
            row.iter().zip(w).map(move |(v, g)| v * inv * g)
        })
        .collect()
}

fn rope(x: &mut [f32], heads: usize, layer: &Layer, inv: &[f32]) {
    let half = layer.rot / 2;
    for (t, row) in x.chunks_mut(heads * HD).enumerate() {
        for head in row.chunks_mut(HD) {
            for (i, &f) in inv.iter().enumerate().take(half) {
                let (s, c) = (t as f32 * f).sin_cos();
                let (i0, i1) = if layer.neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
                let (a, b) = (head[i0], head[i1]);
                head[i0] = a * c - b * s;
                head[i1] = a * s + b * c;
            }
        }
    }
}

fn reference(m: &Model, emb: &[f32]) -> Vec<f32> {
    let t = emb.len() / D;
    let mut resid = emb.to_vec();
    let mut h = rmsnorm(&resid, &m.vectors["0.ln1"]);
    for (l, layer) in LAYERS.iter().enumerate() {
        let mut q = rmsnorm(&matmul(m, &format!("{l}.q"), &h, Some(&format!("{l}.qb"))), &m.vectors[&format!("{l}.qn")]);
        let mut k = rmsnorm(&matmul(m, &format!("{l}.k"), &h, Some(&format!("{l}.kb"))), &m.vectors[&format!("{l}.kn")]);
        let v = f16_round(&matmul(m, &format!("{l}.v"), &h, Some(&format!("{l}.vb"))));
        rope(&mut q, NH, layer, &m.inv_freq[layer.table]);
        rope(&mut k, NKV, layer, &m.inv_freq[layer.table]);
        let k = f16_round(&k);
        let mut att = vec![0.0; t * NH * HD];
        let scale = 1.0 / (HD as f32).sqrt();
        for ti in 0..t {
            let start = layer.window.map_or(0, |w| (ti + 1).saturating_sub(w));
            for hh in 0..NH {
                let kvh = hh / (NH / NKV);
                let qv = &q[(ti * NH + hh) * HD..][..HD];
                let scores: Vec<f32> = (start..=ti)
                    .map(|j| qv.iter().zip(&k[(j * NKV + kvh) * HD..][..HD]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .map(|s| layer.softcap.map_or(s, |c| c * (s / c).tanh()))
                    .collect();
                let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let z: f32 = e.iter().sum();
                for d in 0..HD {
                    att[(ti * NH + hh) * HD + d] =
                        (start..=ti).zip(&e).map(|(j, p)| p * v[(j * NKV + kvh) * HD + d]).sum::<f32>() / z;
                }
            }
        }
        let o = matmul(m, &format!("{l}.o"), &att, None);
        let sum: Vec<f32> = resid.iter().zip(&o).map(|(a, b)| a + b).collect();
        let h2 = rmsnorm(&sum, &m.vectors[&format!("{l}.ln2")]);
        let g = matmul(m, &format!("{l}.gate"), &h2, None);
        let u = matmul(m, &format!("{l}.up"), &h2, None);
        let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        let d = matmul(m, &format!("{l}.down"), &a, None);
        resid = sum.iter().zip(&d).map(|(a, b)| a + b).collect();
        let next = if l + 1 < LAYERS.len() { format!("{}.ln1", l + 1) } else { "lnf".into() };
        h = rmsnorm(&resid, &m.vectors[&next]);
    }
    matmul(m, "lm", &h[(t - 1) * D..], None)
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f32, |a, b| a.max(b.abs())).max(1e-3);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 2e-2 * scale, "{what}[{i}]: device {g} vs reference {w} (scale {scale})");
    }
}

#[test]
fn resident_program_matches_cpu_reference_across_prefill_and_decode() {
    matches_reference(u64::MAX, None);
}

/// Prompts over several tiles of rows and keys, two at once, continued in the
/// middle of a tile and then decoded.
#[test]
fn resident_program_matches_cpu_reference_on_long_prompts() {
    let tables = [(0..40u32).rev().collect::<Vec<_>>(), (40..80u32).collect()];
    for speed in [None, Some(1.0)] {
        run_steps(u64::MAX, speed, &tables, &[&[(0, 71), (1, 45)], &[(0, 1), (1, 37)], &[(0, 50), (1, 1)], &[(0, 1), (1, 1)]], None);
    }
}

/// Every weight in pieces of 7 rows, as on a device that binds little at once.
#[test]
fn resident_program_with_weights_in_pieces_matches_cpu_reference() {
    matches_reference((7 * D * 2 + 4) as u64, None);
}

/// A device so slow that each kernel is a job of its own and prompts run in
/// passes of four tokens, one of which ends no sequence and one holds two.
#[test]
fn resident_program_in_short_jobs_matches_cpu_reference() {
    matches_reference(u64::MAX, Some(1.0));
}

fn matches_reference(limit: u64, speed: Option<f64>) {
    // Sequence lengths over three steps: prefill 6 + 3, decode both, decode B
    // with larger KV buffers.
    run_steps(limit, speed, &[vec![5u32, 0, 3], vec![1u32, 4, 2]], &[&[(0, 6), (1, 3)], &[(0, 1), (1, 1)], &[(1, 1)]], Some(2));
}

/// Runs `steps` of (sequence, new tokens) against the CPU reference. In step
/// `far` a page lies far out.
fn run_steps(limit: u64, speed: Option<f64>, tables: &[Vec<u32>; 2], steps: &[&[(usize, usize)]], far: Option<usize>) {
    let Some(vk) = context() else { return };
    eprintln!("adapter: {:?}", VulkanContext::detect_adapter());
    let vk = Arc::new(vk);
    let mut rng = Rng(0x5eed);
    let model = build_model(&vk, &mut rng, limit);
    let mut prog = DeviceProgram::new(&vk, spec(&model)).unwrap();
    if let Some(speed) = speed {
        prog.assume_speed(speed);
    }

    let mut hist: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    for (si, step) in steps.iter().enumerate() {
        let (mut input, mut positions, mut token_seq, mut last, mut block_tables) = (vec![], vec![], vec![], vec![], vec![]);
        for (slot, &(seq, n)) in step.iter().enumerate() {
            for _ in 0..n {
                let row = rng.vec(D, 1.0);
                positions.push((hist[seq].len() / D) as u32);
                token_seq.push(slot as u32);
                input.extend_from_slice(&row);
                hist[seq].extend_from_slice(&row);
            }
            last.push(positions.len() as u32 - 1);
            block_tables.push(tables[seq].clone());
            if far == Some(si) {
                // A page far out: the KV buffers grow, and what the earlier
                // steps wrote has to move along.
                block_tables[slot][2] = 200;
            }
        }
        let out = prog
            .run(&StepInput { input: &input, positions: &positions, token_seq: &token_seq, last_token: &last, block_tables: &block_tables })
            .unwrap();
        for (slot, &(seq, _)) in step.iter().enumerate() {
            let want = reference(&model, &hist[seq]);
            assert_close(&out[slot * V..][..V], &want, &format!("step {si} seq {seq}"));
        }
    }
    assert!(prog.device_bytes() > 0);
}

#[test]
fn resident_program_rejects_mismatched_shapes() {
    let Some(vk) = context() else { return };
    let vk = Arc::new(vk);
    let mut rng = Rng(7);
    let model = build_model(&vk, &mut rng, u64::MAX);
    let mut bad = spec(&model);
    if let Some(DeviceOp::MatMul { weight, .. }) = bad.ops.iter_mut().find(|op| matches!(op, DeviceOp::MatMul { .. })) {
        *weight = "0.down".into();
    }
    let err = DeviceProgram::new(&vk, bad).err().expect("shape mismatch must be rejected");
    assert!(format!("{err:#}").contains("weight"), "{err:#}");

    let mut missing = spec(&model);
    missing.vectors.remove("0.qn");
    assert!(DeviceProgram::new(&vk, missing).is_err());
}
