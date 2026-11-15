//! MLX #4760 evaluation harness (synthetic, GPU-only, `#[ignore]`).
//!
//! Upstream MLX #4760 keeps `g`/`beta` in float32 inside `fast::gated_delta_update`
//! instead of casting them to the activation dtype (bf16). rMLX does not call that op:
//! it dispatches its own MSL kernel, with `g` already f32. This harness measures what
//! changing the *beta* side would buy here, against an exact f64 CPU recurrence:
//!
//! - `A`  beta = sigmoid(b) computed in bf16 (production today; = mlx-lm 0.31 caller)
//! - `B`  A cast to f32 before the kernel (should be bit-identical to A)
//! - `C`  beta = sigmoid(b.astype(f32)) in f32 (deviates from mlx-lm 0.31)
//! - `gbf` additionally rounds `g` to bf16 (what MLX did before #4760; shows why #4760 matters)
//!
//! Inputs are deterministic and synthetic (Qwen3.5 GDN shape), not a model checkpoint.
//! Results are printed as `RESULT {json}` lines.
#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::print_stdout)]

use super::*;
use rmlx_mlx::{sigmoid, Array, Device, Dtype};
use std::time::Instant;

const HK: usize = 16;
const HV: usize = 48;
const DK: usize = 128;
const DV: usize = 128;

static K_BF16: OnceLock<Result<MetalKernel>> = OnceLock::new();
static K_F32: OnceLock<Result<MetalKernel>> = OnceLock::new();

fn kernel(
    name: &'static str,
    cell: &'static OnceLock<Result<MetalKernel>>,
) -> &'static MetalKernel {
    cell.get_or_init(|| {
        MetalKernel::new(
            name,
            "",
            KERNEL_SOURCE,
            &["q", "k", "v", "g", "beta", "state_in", "T"],
            &["y", "state_out"],
        )
    })
    .as_ref()
    .expect("kernel init")
}

/// Same dispatch as `gated_delta_step_gpu` minus the beta==InT check; separate kernel
/// names per beta dtype so no cache key can alias.
fn dispatch(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    t: usize,
) -> (Array, Array) {
    let kern = if beta.dtype() == Dtype::F32 {
        kernel("gdbeta_exp_f32", &K_F32)
    } else {
        kernel("gdbeta_exp_bf16", &K_BF16)
    };
    let t_bytes = (t as i32).to_le_bytes();
    let t_in = Array::from_bytes(&t_bytes, &[], Dtype::I32).expect("T");
    let mut inv = MetalKernelInvoke::new();
    for a in [q, k, v, g, beta, state, &t_in] {
        inv.add_input(a).expect("input");
    }
    inv.add_output_shape(&[1, t as i32, HV as i32, DV as i32], Dtype::Bf16)
        .expect("o0");
    inv.add_output_shape(&[1, HV as i32, DV as i32, DK as i32], Dtype::F32)
        .expect("o1");
    inv.set_template_dtype("InT", Dtype::Bf16).expect("InT");
    inv.set_template_dtype("StT", Dtype::F32).expect("StT");
    inv.set_template_int("Dk", DK as i32).expect("Dk");
    inv.set_template_int("Dv", DV as i32).expect("Dv");
    inv.set_template_int("Hk", HK as i32).expect("Hk");
    inv.set_template_int("Hv", HV as i32).expect("Hv");
    inv.set_grid(32, DV as i32, HV as i32).expect("grid");
    inv.set_thread_group(32, 4, 1).expect("tg");
    let mut out = kern.apply(inv, Device::Gpu).expect("apply");
    let st = out.remove(1);
    let y = out.remove(0);
    (y, st)
}

// ── bf16 helpers ─────────────────────────────────────────────────────────────
fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}
fn from_bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}
fn bytes_u16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn arr(bytes: &[u8], shape: &[i32], dt: Dtype) -> Array {
    Array::from_bytes(bytes, shape, dt).expect("from_bytes")
}

// ── deterministic RNG ────────────────────────────────────────────────────────
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 {
        let (a, b) = (self.u(), self.u());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
}

struct Inputs {
    t: usize,
    q: Vec<u16>, // [T,Hk,Dk]
    k: Vec<u16>,
    v: Vec<u16>, // [T,Hv,Dv]
    b: Vec<u16>, // [T,Hv] raw beta logits, bf16
    g: Vec<f64>, // [T,Hv] exact decay
}

fn gen(t: usize, seed: u64, rate_lo: f64, rate_hi: f64) -> Inputs {
    let mut r = Rng(seed);
    // mlx-lm: k = Dk^-0.5 * rms_norm(k) (unit L2 norm); q = Dk^-1 * rms_norm(q).
    let unit = |r: &mut Rng, scale: f64, out: &mut Vec<u16>| {
        let mut x = [0f64; DK];
        let mut ss = 0.0;
        for e in &mut x {
            *e = r.n();
            ss += *e * *e;
        }
        let rms = (ss / DK as f64).sqrt();
        for e in x {
            out.push(to_bf16((e / rms * scale) as f32));
        }
    };
    let mut q = Vec::with_capacity(t * HK * DK);
    let mut k = Vec::with_capacity(t * HK * DK);
    for _ in 0..t * HK {
        unit(&mut r, 1.0 / DK as f64, &mut q);
    }
    for _ in 0..t * HK {
        unit(&mut r, (DK as f64).powf(-0.5), &mut k);
    }
    let v: Vec<u16> = (0..t * HV * DV).map(|_| to_bf16(r.n() as f32)).collect();
    // per-head beta-logit offset spreads beta over (0,1); per-token noise on top.
    let boff: Vec<f64> = (0..HV)
        .map(|h| -5.0 + 10.0 * (h as f64 + 0.5) / HV as f64)
        .collect();
    let b: Vec<u16> = (0..t * HV)
        .map(|i| to_bf16((boff[i % HV] + 0.7 * r.n()) as f32))
        .collect();
    // per-head decay rate, log-uniform: g = exp(-rate*jitter) is close to 1 for small rates.
    let (lo, hi) = (rate_lo.ln(), rate_hi.ln());
    let rate: Vec<f64> = (0..HV)
        .map(|h| (lo + (hi - lo) * (h as f64 + 0.5) / HV as f64).exp())
        .collect();
    let g: Vec<f64> = (0..t * HV)
        .map(|i| (-rate[i % HV] * (0.3 * r.n()).exp()).exp())
        .collect();
    Inputs { t, q, k, v, b, g }
}

struct Ref {
    y: Vec<Vec<f64>>,  // per head [T][Dv]
    st: Vec<Vec<f64>>, // per head [Dv][Dk]
}

fn reference(inp: &Inputs) -> Ref {
    let t = inp.t;
    let beta_ref: Vec<f64> = inp
        .b
        .iter()
        .map(|&h| 1.0 / (1.0 + (-f64::from(from_bf16(h))).exp()))
        .collect();
    let nth = std::thread::available_parallelism()
        .map_or(4, std::num::NonZero::get)
        .min(HV);
    let mut res: Vec<Option<(Vec<f64>, Vec<f64>)>> = (0..HV).map(|_| None).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = Mutex::new(&mut res);
    std::thread::scope(|sc| {
        for _ in 0..nth {
            sc.spawn(|| loop {
                let h = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if h >= HV {
                    break;
                }
                let hk = h / (HV / HK);
                let mut s = vec![0f64; DV * DK];
                let mut y = vec![0f64; t * DV];
                let mut kf = [0f64; DK];
                let mut qf = [0f64; DK];
                for ti in 0..t {
                    let g = inp.g[ti * HV + h];
                    let be = beta_ref[ti * HV + h];
                    for d in 0..DK {
                        kf[d] = f64::from(from_bf16(inp.k[(ti * HK + hk) * DK + d]));
                        qf[d] = f64::from(from_bf16(inp.q[(ti * HK + hk) * DK + d]));
                    }
                    for dv in 0..DV {
                        let row = &mut s[dv * DK..(dv + 1) * DK];
                        let mut kv = 0.0;
                        for d in 0..DK {
                            row[d] *= g;
                            kv += row[d] * kf[d];
                        }
                        let delta =
                            (f64::from(from_bf16(inp.v[(ti * HV + h) * DV + dv])) - kv) * be;
                        let mut o = 0.0;
                        for d in 0..DK {
                            row[d] += kf[d] * delta;
                            o += row[d] * qf[d];
                        }
                        y[ti * DV + dv] = o;
                    }
                }
                out.lock().expect("lock")[h] = Some((y, s));
            });
        }
    });
    let mut r = Ref {
        y: vec![],
        st: vec![],
    };
    for x in res {
        let (y, s) = x.expect("head done");
        r.y.push(y);
        r.st.push(s);
    }
    r
}

#[derive(Default, Clone)]
struct Acc {
    se: f64,
    sr: f64,
    max: f64,
}
impl Acc {
    fn add(&mut self, got: f64, want: f64) {
        let e = got - want;
        self.se += e * e;
        self.sr += want * want;
        self.max = self.max.max(e.abs());
    }
    fn rel(&self) -> f64 {
        (self.se / self.sr.max(1e-300)).sqrt()
    }
}

struct Stats {
    y_all: Acc,
    y_q: [Acc; 4],
    st: Acc,
}

fn compare(r: &Ref, y_bits: &[u16], st: &[f32], t: usize) -> Stats {
    let mut s = Stats {
        y_all: Acc::default(),
        y_q: Default::default(),
        st: Acc::default(),
    };
    for h in 0..HV {
        for ti in 0..t {
            let qi = (ti * 4 / t).min(3);
            for dv in 0..DV {
                let got = f64::from(from_bf16(y_bits[(ti * HV + h) * DV + dv]));
                let want = r.y[h][ti * DV + dv];
                s.y_all.add(got, want);
                s.y_q[qi].add(got, want);
            }
        }
        for i in 0..DV * DK {
            s.st.add(f64::from(st[h * DV * DK + i]), r.st[h][i]);
        }
    }
    s
}

fn floor_bf16(r: &Ref, t: usize) -> f64 {
    let mut a = Acc::default();
    for h in 0..HV {
        for i in 0..t * DV {
            let w = r.y[h][i];
            a.add(f64::from(from_bf16(to_bf16(w as f32))), w);
        }
    }
    a.rel()
}

fn read_y(a: &Array) -> Vec<u16> {
    a.eval().expect("eval");
    a.to_bytes()
        .expect("bytes")
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}
fn read_st(a: &Array) -> Vec<f32> {
    a.eval().expect("eval");
    a.to_bytes()
        .expect("bytes")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn run_case(t: usize, seed: u64, rate_lo: f64, rate_hi: f64, label: &str) {
    let t0 = Instant::now();
    let inp = gen(t, seed, rate_lo, rate_hi);
    let reference = reference(&inp);
    let ref_s = t0.elapsed().as_secs_f64();
    let ti = t as i32;
    let q = arr(
        &bytes_u16(&inp.q),
        &[1, ti, HK as i32, DK as i32],
        Dtype::Bf16,
    );
    let k = arr(
        &bytes_u16(&inp.k),
        &[1, ti, HK as i32, DK as i32],
        Dtype::Bf16,
    );
    let v = arr(
        &bytes_u16(&inp.v),
        &[1, ti, HV as i32, DV as i32],
        Dtype::Bf16,
    );
    let b = arr(&bytes_u16(&inp.b), &[1, ti, HV as i32], Dtype::Bf16);
    let g32: Vec<f32> = inp.g.iter().map(|&x| x as f32).collect();
    let gbf: Vec<f32> = g32.iter().map(|&x| from_bf16(to_bf16(x))).collect();
    let g_f32 = arr(&bytes_f32(&g32), &[1, ti, HV as i32], Dtype::F32);
    let g_bf = arr(&bytes_f32(&gbf), &[1, ti, HV as i32], Dtype::F32);
    let st0 = arr(
        &bytes_f32(&vec![0f32; HV * DV * DK]),
        &[1, HV as i32, DV as i32, DK as i32],
        Dtype::F32,
    );

    let beta_a = sigmoid(&b, Device::Gpu).expect("sig bf16"); // bf16 sigmoid (production)
    assert_eq!(beta_a.dtype(), Dtype::Bf16);
    let beta_b = beta_a.astype(Dtype::F32, Device::Gpu).expect("cast");
    let beta_c = sigmoid(
        &b.astype(Dtype::F32, Device::Gpu).expect("cast b"),
        Device::Gpu,
    )
    .expect("sig f32");

    // beta quantisation error itself (no recurrence): rel L2 vs exact sigmoid.
    let exact: Vec<f64> = inp
        .b
        .iter()
        .map(|&h| 1.0 / (1.0 + (-f64::from(from_bf16(h))).exp()))
        .collect();
    let beta_err = |a: &Array| {
        let a32 = a.astype(Dtype::F32, Device::Gpu).expect("c");
        let v = read_st(&a32);
        let mut acc = Acc::default();
        for (x, w) in v.iter().zip(&exact) {
            acc.add(f64::from(*x), *w);
        }
        (acc.rel(), acc.max)
    };

    let floor = floor_bf16(&reference, t);
    let cases: [(&str, &Array, &Array); 5] = [
        ("A_gf32", &g_f32, &beta_a),
        ("B_gf32", &g_f32, &beta_b),
        ("C_gf32", &g_f32, &beta_c),
        ("A_gbf16", &g_bf, &beta_a),
        ("C_gbf16", &g_bf, &beta_c),
    ];
    let mut bits: Vec<(Vec<u16>, Vec<f32>)> = vec![];
    let mut metrics = vec![];
    for (name, g, beta) in cases {
        let (y, st) = dispatch(&q, &k, &v, g, beta, &st0, t);
        let (yb, sb) = (read_y(&y), read_st(&st));
        let s = compare(&reference, &yb, &sb, t);
        println!(
            "RESULT {{\"kind\":\"accuracy\",\"label\":\"{label}\",\"T\":{t},\"variant\":\"{name}\",\"y_rel_l2\":{:.6e},\"y_max_abs\":{:.6e},\"y_rel_l2_quarters\":[{:.4e},{:.4e},{:.4e},{:.4e}],\"state_rel_l2\":{:.6e},\"state_max_abs\":{:.6e},\"bf16_output_floor_rel_l2\":{:.6e}}}",
            s.y_all.rel(), s.y_all.max, s.y_q[0].rel(), s.y_q[1].rel(), s.y_q[2].rel(), s.y_q[3].rel(), s.st.rel(), s.st.max, floor
        );
        assert!(s.y_all.rel().is_finite() && s.st.rel().is_finite());
        metrics.push((s.y_all.rel(), s.st.rel()));
        bits.push((yb, sb));
    }
    let ab_same = bits[0].0 == bits[1].0
        && bits[0]
            .1
            .iter()
            .zip(&bits[1].1)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let (ra, ma) = beta_err(&beta_a);
    let (rc, mc) = beta_err(&beta_c);
    // production entry point vs harness dispatch (bf16 beta) — guards the harness itself.
    let (yp, sp) =
        gated_delta_step_gpu(&q, &k, &v, &g_f32, &beta_a, &st0, Device::Gpu).expect("prod");
    let prod_same = read_y(&yp) == bits[0].0
        && read_st(&sp)
            .iter()
            .zip(&bits[0].1)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "RESULT {{\"kind\":\"summary\",\"label\":\"{label}\",\"T\":{t},\"A_equals_B_bitwise\":{ab_same},\"harness_equals_production_bitwise\":{prod_same},\"beta_A_rel_l2\":{ra:.4e},\"beta_A_max_abs\":{ma:.4e},\"beta_C_rel_l2\":{rc:.4e},\"beta_C_max_abs\":{mc:.4e},\"ref_seconds\":{ref_s:.1}}}"
    );
    assert!(ab_same, "A and B must be bit-identical");
    assert!(prod_same, "harness dispatch must equal production kernel");
    assert!(
        metrics[2].0 < metrics[0].0,
        "f32 sigmoid reduces output error on this fixture"
    );
    assert!(
        metrics[2].1 < metrics[0].1 * 0.01,
        "f32 sigmoid reduces state error on this fixture"
    );
    assert!(
        metrics[2].0 <= floor * 1.01,
        "C reaches the bf16 output rounding floor"
    );
}

#[test]
#[ignore = "GPU Metal context + minutes of CPU f64 reference — run serially under the rmlx claim"]
fn beta_f32_accuracy_t512() {
    run_case(512, 4760, 1e-4, 0.5, "g_near_1_rates_1e-4..0.5");
}
#[test]
#[ignore = "GPU Metal context + minutes of CPU f64 reference — run serially under the rmlx claim"]
fn beta_f32_accuracy_t4096() {
    run_case(4096, 4761, 1e-4, 0.5, "g_near_1_rates_1e-4..0.5");
}
#[test]
#[ignore = "GPU Metal context + minutes of CPU f64 reference — run serially under the rmlx claim"]
fn beta_f32_accuracy_t16384() {
    run_case(16384, 4762, 1e-4, 0.5, "g_near_1_rates_1e-4..0.5");
}
#[test]
#[ignore = "GPU Metal context + minutes of CPU f64 reference — run serially under the rmlx claim"]
fn beta_f32_accuracy_t65536() {
    run_case(65536, 4763, 1e-4, 0.5, "g_near_1_rates_1e-4..0.5");
}
#[test]
#[ignore = "GPU Metal context + minutes of CPU f64 reference — run serially under the rmlx claim"]
fn beta_f32_accuracy_t16384_fast_decay() {
    run_case(16384, 4764, 0.02, 2.0, "g_faster_decay_rates_0.02..2");
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("nan"));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[ignore = "GPU Metal timing -- run serially under the rmlx claim on an otherwise idle GPU"]
fn beta_f32_timing() {
    for &(t, reps) in &[(1usize, 400usize), (64, 200), (2048, 60), (8192, 30)] {
        let inp = gen(t, 99, 1e-4, 0.5);
        let ti = t as i32;
        let q = arr(
            &bytes_u16(&inp.q),
            &[1, ti, HK as i32, DK as i32],
            Dtype::Bf16,
        );
        let k = arr(
            &bytes_u16(&inp.k),
            &[1, ti, HK as i32, DK as i32],
            Dtype::Bf16,
        );
        let v = arr(
            &bytes_u16(&inp.v),
            &[1, ti, HV as i32, DV as i32],
            Dtype::Bf16,
        );
        let b = arr(&bytes_u16(&inp.b), &[1, ti, HV as i32], Dtype::Bf16);
        let g32: Vec<f32> = inp.g.iter().map(|&x| x as f32).collect();
        let g = arr(&bytes_f32(&g32), &[1, ti, HV as i32], Dtype::F32);
        let st0 = arr(
            &bytes_f32(&vec![0f32; HV * DV * DK]),
            &[1, HV as i32, DV as i32, DK as i32],
            Dtype::F32,
        );
        for a in [&q, &k, &v, &b, &g, &st0] {
            a.eval().expect("eval in");
        }
        let beta_a = sigmoid(&b, Device::Gpu).expect("s");
        let beta_b = beta_a.astype(Dtype::F32, Device::Gpu).expect("c");
        let beta_c =
            sigmoid(&b.astype(Dtype::F32, Device::Gpu).expect("c"), Device::Gpu).expect("s");
        for be in [&beta_a, &beta_b, &beta_c] {
            be.eval().expect("eval beta");
        }
        let mut samples: Vec<Vec<f64>> = vec![vec![]; 7];
        let names = [
            "A_kernel_only",
            "B_kernel_only",
            "C_kernel_only",
            "A_sigmoid+kernel",
            "B_sigmoid+cast+kernel",
            "C_sigmoid+kernel",
            "A_production_entry",
        ];
        for rep in 0..(reps + 7) {
            // Each seven-repetition block balances every start position.
            for j in 0..7 {
                let i = (j + rep) % 7;
                let start = Instant::now();
                let (y, st) = match i {
                    0 => dispatch(&q, &k, &v, &g, &beta_a, &st0, t),
                    1 => dispatch(&q, &k, &v, &g, &beta_b, &st0, t),
                    2 => dispatch(&q, &k, &v, &g, &beta_c, &st0, t),
                    3 => {
                        let be = sigmoid(&b, Device::Gpu).expect("s");
                        dispatch(&q, &k, &v, &g, &be, &st0, t)
                    }
                    4 => {
                        let be = sigmoid(&b, Device::Gpu)
                            .expect("s")
                            .astype(Dtype::F32, Device::Gpu)
                            .expect("c");
                        dispatch(&q, &k, &v, &g, &be, &st0, t)
                    }
                    5 => {
                        let be =
                            sigmoid(&b.astype(Dtype::F32, Device::Gpu).expect("c"), Device::Gpu)
                                .expect("s");
                        dispatch(&q, &k, &v, &g, &be, &st0, t)
                    }
                    _ => {
                        gated_delta_step_gpu(&q, &k, &v, &g, &beta_a, &st0, Device::Gpu).expect("p")
                    }
                };
                y.eval().expect("e");
                st.eval().expect("e");
                if rep >= 7 {
                    samples[i].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        for (i, n) in names.iter().enumerate() {
            let mut v = samples[i].clone();
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            println!(
                "RESULT {{\"kind\":\"timing\",\"T\":{t},\"variant\":\"{n}\",\"n\":{},\"median_ms\":{:.6},\"p10_ms\":{:.6},\"p90_ms\":{:.6},\"min_ms\":{:.6},\"mean_ms\":{:.6},\"samples_ms\":{:?}}}",
                v.len(), pct(&mut v, 0.5), pct(&mut v, 0.1), pct(&mut v, 0.9), pct(&mut v, 0.0), mean, samples[i]
            );
        }
    }
}

#[test]
#[ignore = "GPU Metal context -- run serially under the rmlx claim"]
fn beta_f32_chunked_prefill_decode_state_handoff() {
    let t = 257usize;
    let inp = gen(t, 4765, 1e-4, 0.5);
    let q = arr(
        &bytes_u16(&inp.q),
        &[1, t as i32, HK as i32, DK as i32],
        Dtype::Bf16,
    );
    let k = arr(
        &bytes_u16(&inp.k),
        &[1, t as i32, HK as i32, DK as i32],
        Dtype::Bf16,
    );
    let v = arr(
        &bytes_u16(&inp.v),
        &[1, t as i32, HV as i32, DV as i32],
        Dtype::Bf16,
    );
    let b = arr(&bytes_u16(&inp.b), &[1, t as i32, HV as i32], Dtype::Bf16);
    let g32: Vec<f32> = inp.g.iter().map(|&x| x as f32).collect();
    let g = arr(&bytes_f32(&g32), &[1, t as i32, HV as i32], Dtype::F32);
    let st0 = arr(
        &bytes_f32(&vec![0f32; HV * DV * DK]),
        &[1, HV as i32, DV as i32, DK as i32],
        Dtype::F32,
    );
    let ba = sigmoid(&b, Device::Gpu).expect("sigmoid");
    let bb = ba.astype(Dtype::F32, Device::Gpu).expect("cast");
    let bc = sigmoid(
        &b.astype(Dtype::F32, Device::Gpu).expect("cast"),
        Device::Gpu,
    )
    .expect("sigmoid");
    for (name, beta) in [("A", ba), ("B", bb), ("C", bc)] {
        let (y, st) = dispatch(&q, &k, &v, &g, &beta, &st0, t);
        let expected_y = read_y(&y);
        let expected_st = read_st(&st);
        let bbytes = beta.to_bytes().expect("bytes");
        let stride = if beta.dtype() == Dtype::F32 { 4 } else { 2 };
        for chunk in [1usize, 7, 64] {
            let mut state = st0.try_clone().expect("clone");
            let mut combined = vec![];
            for start in (0..t).step_by(chunk) {
                let end = (start + chunk).min(t);
                let n = (end - start) as i32;
                let qc = arr(
                    &bytes_u16(&inp.q[start * HK * DK..end * HK * DK]),
                    &[1, n, HK as i32, DK as i32],
                    Dtype::Bf16,
                );
                let kc = arr(
                    &bytes_u16(&inp.k[start * HK * DK..end * HK * DK]),
                    &[1, n, HK as i32, DK as i32],
                    Dtype::Bf16,
                );
                let vc = arr(
                    &bytes_u16(&inp.v[start * HV * DV..end * HV * DV]),
                    &[1, n, HV as i32, DV as i32],
                    Dtype::Bf16,
                );
                let gc = arr(
                    &bytes_f32(&g32[start * HV..end * HV]),
                    &[1, n, HV as i32],
                    Dtype::F32,
                );
                let be = arr(
                    &bbytes[start * HV * stride..end * HV * stride],
                    &[1, n, HV as i32],
                    beta.dtype(),
                );
                let (yc, next) = dispatch(&qc, &kc, &vc, &gc, &be, &state, end - start);
                combined.extend(read_y(&yc));
                next.eval().expect("eval state");
                state = next;
            }
            assert_eq!(combined, expected_y, "{name} chunk={chunk} output");
            assert!(
                read_st(&state)
                    .iter()
                    .zip(&expected_st)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name} chunk={chunk} state"
            );
            println!("RESULT {{\"kind\":\"handoff\",\"variant\":\"{name}\",\"T\":{t},\"chunk\":{chunk},\"bitwise_equal\":true}}");
        }
    }
}
