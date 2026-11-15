//! CPU-only geometry oracles; real-model fidelity is a separate gate.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "unit-test scaffolding: a panic is how an assertion failure surfaces"
)]

use super::*;
#[test]
fn explicit_head_dimension_is_not_hidden_div_heads() {
    // A tiny structural config with the same nonstandard projection ratio.
    let cfg: Config = serde_json::from_value(serde_json::json!({
        "model_type":"paddleocr_vl","hidden_size":1024,"head_dim":128,
        "num_attention_heads":16,"num_key_value_heads":2,"num_hidden_layers":18,
        "intermediate_size":3072,"vocab_size":103424,"image_token_id":100295,
        "eos_token_id":2,"rms_norm_eps":0.00001,"rope_theta":500000,
        "rope_scaling":{"mrope_section":[16,24,24]},"use_bias":false,
        "use_3d_rope":true,"rope_is_neox_style":true,"tie_word_embeddings":false,
        "vision_config":{"hidden_size":1152,"num_hidden_layers":27,
        "num_attention_heads":16,"intermediate_size":4304,"patch_size":14,
        "spatial_merge_size":2,"layer_norm_eps":0.000001}
    }))
    .unwrap();
    cfg.validate().unwrap();
    assert_ne!(cfg.head_dim, cfg.hidden_size / cfg.num_attention_heads);
}
#[test]
fn sectioned_half_split_repeats_axis_sections() {
    let (c, s) = mrope(&[[2, 5, 11]], 128, 500000.0, &[16, 24, 24]).unwrap();
    for j in 0..64 {
        let axis = if j < 16 {
            2.0
        } else if j < 40 {
            5.0
        } else {
            11.0
        };
        let angle = axis * 500000f32.powf(-((2 * j) as f32) / 128.0);
        assert!((c[j] - angle.cos()).abs() < 1e-6);
        assert_eq!(c[j], c[j + 64]);
        assert_eq!(s[j], s[j + 64]);
    }
    assert!(mrope(&[[0; 3]], 128, 500000.0, &[32, 48, 48]).is_err());
}
#[test]
fn image_positions_and_decode_delta_are_request_local() {
    let (p, next) = positions(14, 3, 2, 4).unwrap();
    assert_eq!(p.len(), 14);
    assert_eq!(p[3], [3, 3, 3]);
    assert_eq!(p[10], [3, 4, 6]);
    assert_eq!(p[11], [7, 7, 7]);
    assert_eq!(next, 10);
    let (b, bnext) = positions(8, 2, 2, 2).unwrap();
    assert_eq!(b[6], [4; 3]);
    assert_eq!(bnext, 6);
    assert_eq!(positions(14, 3, 2, 4).unwrap(), (p, next));
    assert!(positions(4, 3, 2, 4).is_err());
}
#[test]
fn resize_uses_python_ties_to_even_and_area_bounds() {
    use super::processor::smart_resize;
    assert_eq!(smart_resize(140, 196, 28, 1, 1000000).unwrap(), (140, 196));
    assert_eq!(smart_resize(126, 126, 28, 1, 1000000).unwrap(), (112, 112));
    assert_eq!(
        smart_resize(64, 1562, 28, 112896, 1003520).unwrap(),
        (84, 1680)
    );
    assert!(smart_resize(0, 5, 28, 112896, 1003520).is_err());
    assert!(smart_resize(28, 10000, 28, 112896, 1003520).is_err());
}
