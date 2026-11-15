//! Opt-in reference oracle. Generate `tmp/gdn-reference.json` under RMLX_HOME
//! with mlx-lm on the same checkpoint first. No generated data is checked in.
//! Teacher forcing keeps each backend on identical input/cache histories.
#![allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::print_stdout,
    clippy::panic
)]
use rmlx_kv_quant::{KvCache, KvQuant, LinearAttnCache};
use rmlx_mlx::{Array, Device, Dtype};
use rmlx_models::arch::{self, Architecture};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    model: String,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    name: String,
    chunks: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
}

#[test]
#[ignore = "loads a real checkpoint and drives Metal; run serially under the claim"]
fn qwen35_teacher_forced_logits_match_mlx_lm_reference() {
    let path = rmlx_core::paths::home().join("tmp/gdn-reference.json");
    let fixture: Fixture =
        serde_json::from_slice(&std::fs::read(path).expect("reference fixture required"))
            .expect("fixture JSON");
    let model = arch::load_model(
        std::path::Path::new(&fixture.model),
        Device::Gpu,
        &arch::LoadOpts::default(),
    )
    .expect("load");
    let Architecture::Qwen3_5Moe(ref m) = model else {
        panic!("Qwen3.5 hybrid required")
    };
    println!(
        "resolved_arch={} sparse_moe={} experts={} batched_decode={}",
        m.arch_class(),
        m.has_sparse_moe_layers(),
        m.cfg.num_experts,
        model.supports_batched_decode()
    );
    let mut checked = 0;
    let mut failures = Vec::new();
    for case in &fixture.cases {
        assert_eq!(case.chunks.len(), case.logits.len());
        let mut kv: Vec<_> = (0..m.cfg.num_hidden_layers)
            .map(|_| KvCache::with_quant(KvQuant::None))
            .collect();
        let mut linear: Vec<_> = (0..m.cfg.num_hidden_layers)
            .map(|_| LinearAttnCache::default())
            .collect();
        for (step, (ids, expected)) in case.chunks.iter().zip(&case.logits).enumerate() {
            let logits = m
                .forward_seq_with_cache(ids, Some(&mut kv), Some(&mut linear), Device::Gpu)
                .expect("forward");
            let f = logits.astype(Dtype::F32, Device::Gpu).expect("f32");
            Array::eval(&f).expect("eval");
            let bytes = f.to_bytes().expect("bytes");
            let actual: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().expect("f32")))
                .collect();
            assert_eq!(actual.len(), expected.len());
            let max_abs = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let sq_err: f64 = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            let sq_ref: f64 = expected.iter().map(|b| f64::from(*b).powi(2)).sum();
            let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
            let top = |xs: &[f32]| {
                xs.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .expect("vocab")
                    .0
            };
            let a_top = top(&actual);
            let e_top = top(expected);
            let regret = expected[e_top] - expected[a_top];
            println!("case={} step={step} max_abs={max_abs:.6} rel_rms={rel_rms:.6} argmax_actual={a_top} argmax_ref={e_top} reference_regret={regret:.6}", case.name);
            assert!(actual.iter().all(|x| x.is_finite()));
            // Declared before the first GPU run, not tuned to observed deltas.
            if max_abs > 1.0 || rel_rms > 0.02 || (a_top != e_top && regret > 0.5) {
                failures.push(format!(
                    "{} step {step}: max_abs={max_abs} rel_rms={rel_rms} regret={regret}",
                    case.name
                ));
            }
            checked += 1;
        }
    }
    assert!(
        checked >= 12,
        "oracle requires prefill, cached decode and split-prefill coverage"
    );
    println!("reference-logits oracle checked {checked} rows");
    assert!(
        failures.is_empty(),
        "reference oracle failures: {failures:?}"
    );
}
