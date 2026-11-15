//! Last-position residual diagnostic versus a Python layer dump.
//! Localization aid only; the full-model logits oracle is the correctness gate.
#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::print_stdout)]
use rmlx_kv_quant::{KvCache, KvQuant, LinearAttnCache};
use rmlx_mlx::{Array, Device, Dtype};

#[derive(serde::Deserialize)]
struct Reference {
    model: String,
    ids: Vec<u32>,
    rows: Vec<Vec<f32>>,
}

#[test]
#[ignore = "loads a real model and drives Metal for a diagnostic layer comparison"]
fn qwen35_layer_reference_diagnostic() {
    let p = rmlx_core::paths::home().join("tmp/layer-reference.json");
    let f: Reference = serde_json::from_slice(&std::fs::read(p).expect("fixture")).expect("JSON");
    let m = super::load_from_path(std::path::Path::new(&f.model)).expect("model");
    let d = Device::Gpu;
    let ids: Vec<i32> = f.ids.iter().map(|x| *x as i32).collect();
    let mut h = m.embed_token_ids(&ids, d).expect("embed");
    let mut kv: Vec<_> = (0..m.cfg.num_hidden_layers)
        .map(|_| KvCache::with_quant(KvQuant::None))
        .collect();
    let mut lin: Vec<_> = (0..m.cfg.num_hidden_layers)
        .map(|_| LinearAttnCache::default())
        .collect();
    for i in 0..=m.layers.len() {
        if i > 0 {
            h = m.layers[i - 1]
                .forward(&h, 0, Some(&mut kv[i - 1]), Some(&mut lin[i - 1]), None, d)
                .expect("layer");
        }
        let shape = h.shape();
        let row = h
            .slice(
                &[0, shape[1] - 1, 0],
                &[1, shape[1], shape[2]],
                &[1, 1, 1],
                d,
            )
            .expect("row")
            .astype(Dtype::F32, d)
            .expect("cast");
        Array::eval(&row).expect("eval");
        let xs: Vec<f32> = row
            .to_bytes()
            .expect("bytes")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("f32")))
            .collect();
        let max = xs
            .iter()
            .zip(&f.rows[i])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let rmse = (xs
            .iter()
            .zip(&f.rows[i])
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / xs.len() as f64)
            .sqrt();
        println!("layer={i} max_abs={max:.6} rmse={rmse:.6}");
    }
}
