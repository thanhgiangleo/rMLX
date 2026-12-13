//! Small-magnitude Q/K exposes an unscaled epsilon; typical unit-scale inputs
//! barely move and would let the pre-fix implementation pass accidentally.
#![allow(clippy::indexing_slicing, clippy::expect_used)]
use super::{normalize_qk_qwen4, normalize_qk_rms, qwen4_gated_norm_scale};
use rmlx_mlx::{Array, Device, Dtype};

#[test]
fn qk_rms_epsilon_matches_l2_reference_at_multiple_head_dims() {
    let _ = rmlx_mlx::zeros(&[1], Dtype::F32, Device::Cpu).expect("initialize MLX CPU stream");
    for dim in [64, 128, 256] {
        let values: Vec<f32> = (0..2 * dim)
            .map(|i| (i as f32 % 7.0 - 3.0) * 1e-5)
            .collect();
        let input = Array::from_f32_slice(&values, &[1, 2, 1, dim as i32]).expect("input");
        let (q, k) = normalize_qk_rms(&input, &input, dim, Device::Cpu).expect("normalize");
        for output in [q, k] {
            Array::eval(&output).expect("eval");
            let bytes = output.to_bytes().expect("bytes");
            for (row, actual) in values.chunks_exact(dim).zip(bytes.chunks_exact(dim * 4)) {
                // Independent scalar formula, not another call of RMSNorm.
                let sum_sq: f64 = row.iter().map(|x| f64::from(*x).powi(2)).sum();
                let denom = ((sum_sq + 1e-6) / dim as f64).sqrt();
                for (&x, b) in row.iter().zip(actual.chunks_exact(4)) {
                    let got = f32::from_le_bytes(b.try_into().expect("f32"));
                    let want = (f64::from(x) / denom) as f32;
                    assert!((got - want).abs() < 2e-6, "dim={dim}: {got} != {want}");
                    let wrong = x / ((sum_sq / dim as f64 + 1e-6).sqrt() as f32);
                    if x.abs() > 1e-6 {
                        assert!(
                            (got - wrong).abs() > 1e-3,
                            "fixture must detect old epsilon"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn qk_zero_rows_remain_finite_zero() {
    let _ = rmlx_mlx::zeros(&[1], Dtype::F32, Device::Cpu).expect("initialize MLX CPU stream");
    let z = Array::from_f32_slice(&[0.0; 128], &[1, 1, 1, 128]).expect("zeros");
    let (q, k) = normalize_qk_rms(&z, &z, 128, Device::Cpu).expect("normalize");
    for a in [q, k] {
        Array::eval(&a).expect("eval");
        for b in a.to_bytes().expect("bytes").chunks_exact(4) {
            let x = f32::from_le_bytes(b.try_into().expect("f32"));
            assert!(x.is_finite() && x.abs() < f32::EPSILON);
        }
    }
}

#[derive(serde::Deserialize)]
struct ReferenceRow {
    shape: Vec<i32>,
    dtype: String,
    q: Vec<f32>,
    k: Vec<f32>,
    expected_q: Vec<f32>,
    expected_k: Vec<f32>,
}

#[test]
#[ignore = "loads captured production Q/K values and drives Metal; run under claim"]
fn qk_gpu_matches_python_on_checkpoint_and_small_magnitude_rows() {
    let _ = rmlx_mlx::zeros(&[1], Dtype::F32, Device::Cpu).expect("initialize MLX CPU stream");
    use rmlx_mlx::{multiply, rms_norm, scalar_f32, Dtype};
    let path = rmlx_core::paths::home().join("tmp/qk-reference.json");
    let rows: Vec<ReferenceRow> =
        serde_json::from_slice(&std::fs::read(path).expect("reference required")).expect("JSON");
    assert!(rows.len() >= 9);
    let mut old_formula_detected = 0;
    for row in &rows {
        let dev = Device::Gpu;
        let dtype = if row.dtype.contains("bfloat16") {
            Dtype::Bf16
        } else {
            Dtype::F32
        };
        let q = Array::from_f32_slice(&row.q, &row.shape)
            .expect("q")
            .astype(dtype, dev)
            .expect("cast");
        let k = Array::from_f32_slice(&row.k, &row.shape)
            .expect("k")
            .astype(dtype, dev)
            .expect("cast");
        let dim = *row.shape.last().expect("head dim") as usize;
        let (qn, kn) = normalize_qk_rms(&q, &k, dim, dev).expect("normalize");
        let inv = (dim as f32).powf(-0.5);
        for (input, normed, expected, scale) in [
            (&q, qn, &row.expected_q, inv * inv),
            (&k, kn, &row.expected_k, inv),
        ] {
            let scale_arr = scalar_f32(scale).astype(dtype, dev).expect("scale");
            let out = multiply(&normed, &scale_arr, dev)
                .expect("scale output")
                .astype(Dtype::F32, dev)
                .expect("f32");
            let old = multiply(
                &rms_norm(input, None, 1e-6, dev).expect("old norm"),
                &scale_arr,
                dev,
            )
            .expect("old scale")
            .astype(Dtype::F32, dev)
            .expect("old f32");
            Array::eval(&out).expect("eval");
            Array::eval(&old).expect("eval old");
            let values = |a: &Array| {
                a.to_bytes()
                    .expect("bytes")
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().expect("f32")))
                    .collect::<Vec<_>>()
            };
            let actual = values(&out);
            let wrong = values(&old);
            let peak = expected.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            // Two bf16 ulps relative to the row peak; f32 has a much tighter bound.
            let bound = if dtype == Dtype::Bf16 {
                peak * 0.016 + 1e-7
            } else {
                peak * 2e-6 + 1e-8
            };
            let err = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let old_err = wrong
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                err <= bound,
                "dim={dim} dtype={dtype:?} err={err} bound={bound}"
            );
            if old_err > bound * 10.0 {
                old_formula_detected += 1;
            }
        }
    }
    assert!(
        old_formula_detected >= 6,
        "small-magnitude controls must reject old epsilon"
    );
}

#[test]
fn gdn_softplus_matches_native_bf16_and_stays_finite() {
    let _ = rmlx_mlx::zeros(&[1], Dtype::F32, Device::Cpu).expect("initialize MLX CPU stream");
    use rmlx_mlx::{logaddexp, scalar_f32, Dtype};
    let x = Array::from_f32_slice(
        &[-1000.0, -3.78125, -1.2578125, 0.0, 1.953125, 1000.0],
        &[6],
    )
    .expect("input")
    .astype(Dtype::Bf16, Device::Cpu)
    .expect("bf16");
    let out = super::softplus(&x, Device::Cpu).expect("softplus");
    let zero = scalar_f32(0.0)
        .astype(Dtype::Bf16, Device::Cpu)
        .expect("zero");
    let reference = logaddexp(&x, &zero, Device::Cpu).expect("native");
    Array::eval(&out).expect("eval");
    Array::eval(&reference).expect("eval");
    assert_eq!(
        out.to_bytes().expect("out"),
        reference.to_bytes().expect("ref")
    );
    let f = out.astype(Dtype::F32, Device::Cpu).expect("float");
    Array::eval(&f).expect("eval");
    assert!(f
        .to_bytes()
        .expect("bytes")
        .chunks_exact(4)
        .all(|b| f32::from_le_bytes(b.try_into().expect("f32")).is_finite()));
}

#[test]
fn precise_gate_rounds_after_f32_product_not_between_bf16_ops() {
    let _ = rmlx_mlx::zeros(&[1], Dtype::F32, Device::Cpu).expect("initialize MLX CPU stream");
    use rmlx_mlx::Dtype;
    let dev = Device::Cpu;
    let gates: Vec<f32> = (-128..128).map(|i| i as f32 / 32.0).collect();
    let norms: Vec<f32> = (0..256).map(|i| (i as f32 % 19.0 - 9.0) / 8.0).collect();
    let gate = Array::from_f32_slice(&gates, &[256])
        .expect("gate")
        .astype(Dtype::Bf16, dev)
        .expect("bf16");
    let norm = Array::from_f32_slice(&norms, &[256])
        .expect("norm")
        .astype(Dtype::Bf16, dev)
        .expect("bf16");
    let fixed = super::precise_gate(&norm, &gate, Dtype::Bf16, super::OutputGate::Silu, dev)
        .expect("precise");
    let old =
        rmlx_mlx::multiply(&norm, &rmlx_mlx::silu(&gate, dev).expect("silu"), dev).expect("old");
    let fixed = fixed.astype(Dtype::F32, dev).expect("f32");
    let old = old.astype(Dtype::F32, dev).expect("f32");
    Array::eval(&fixed).expect("eval");
    Array::eval(&old).expect("eval");
    let bytes = fixed.to_bytes().expect("bytes");
    let old_bytes = old.to_bytes().expect("old bytes");
    let mut old_misses = 0;
    for (i, row) in bytes.chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes(row.try_into().expect("f32"));
        let g = f64::from(gates[i]);
        let want = f64::from(norms[i]) * g / (1.0 + (-g).exp());
        // f64 independent reference; rounding to bf16 is at most 0.4%.
        let bound = want.abs() * 0.004 + 1e-7;
        assert!((f64::from(got) - want).abs() <= bound);
        let old_value =
            f32::from_le_bytes(old_bytes[i * 4..i * 4 + 4].try_into().expect("old f32"));
        if (f64::from(old_value) - want).abs() > bound {
            old_misses += 1;
        }
    }
    assert!(
        old_misses > 0,
        "fixture must catch the premature bf16 rounding"
    );
}

#[test]
fn qwen4_qk_l2_matches_independent_transformers_formula() {
    use rmlx_mlx::{multiply, Dtype};

    let _ = rmlx_mlx::zeros(&[1], Dtype::F32, Device::Cpu).expect("initialize MLX CPU stream");
    let dev = Device::Cpu;
    let values = [1.0_f32, -2.0, 3.0, -4.0, 1e-5, -2e-5, 0.0, 3e-5];
    let input = Array::from_f32_slice(&values, &[1, 2, 1, 4]).expect("input");
    let (q, k) = normalize_qk_qwen4(&input, &input, dev).expect("Qwen4 L2");
    let inv_sqrt_d = 0.5_f32;
    let scale = Array::from_f32_slice(&[inv_sqrt_d], &[]).expect("scale");
    let q = multiply(&q, &scale, dev)
        .expect("query scale")
        .astype(Dtype::F32, dev)
        .expect("f32");
    let k = k.astype(Dtype::F32, dev).expect("f32");
    Array::eval(&q).expect("eval q");
    Array::eval(&k).expect("eval k");
    let qb = q.to_bytes().expect("q bytes");
    let kb = k.to_bytes().expect("k bytes");
    for row in 0..2 {
        let xs = &values[row * 4..row * 4 + 4];
        let norm = (xs.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() + 1e-6).sqrt();
        for col in 0..4 {
            let idx = row * 4 + col;
            let got_q = f32::from_le_bytes(qb[idx * 4..idx * 4 + 4].try_into().expect("q"));
            let got_k = f32::from_le_bytes(kb[idx * 4..idx * 4 + 4].try_into().expect("k"));
            let expected = (f64::from(xs[col]) / norm) as f32;
            assert!((got_q - expected * inv_sqrt_d).abs() < 1e-6);
            assert!((got_k - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn qwen4_gated_rmsnorm_uses_one_plus_zero_centered_weight() {
    let dev = Device::Cpu;
    let zero = Array::from_f32_slice(&[0.0, 0.5, -0.25], &[3]).expect("weights");
    let scale = qwen4_gated_norm_scale(&zero, dev).expect("effective Qwen4 gamma");
    scale.eval().expect("eval scale");
    let bytes = scale.to_bytes().expect("scale bytes");
    let values = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().expect("f32")))
        .collect::<Vec<_>>();
    assert_eq!(values, [1.0, 1.5, 0.75]);
}
