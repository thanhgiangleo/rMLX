use super::{PleHasher, Qwen4ExpConfig};

#[allow(
    clippy::unwrap_used,
    reason = "inline JSON test fixture should fail loudly"
)]
fn fixture() -> Qwen4ExpConfig {
    let json = r#"{
      "architectures":["Qwen4MoeForConditionalGeneration"],
      "text_config":{
        "num_hidden_layers":4,"hidden_size":256,"num_attention_heads":4,
        "num_key_value_heads":2,"vocab_size":1024,"num_experts":8,
        "num_experts_per_tok":2,"moe_intermediate_size":128,
        "shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":32,
        "linear_num_value_heads":8,"linear_num_key_heads":4,
        "linear_key_head_dim":32,"linear_value_head_dim":32,
        "linear_conv_kernel_dim":4,"indexer_n_heads":4,"indexer_kv_heads":1,
        "indexer_head_dim":64,"indexer_budget":16,"indexer_compress_ratio":4,
        "ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":100,
        "ple_embed_dim":256,"ple_layer_ids":[2],"ple_conv_kernel_size":4,
        "layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention"],
        "eos_token_id":[2,3]
      }
    }"#;
    let cfg: rmlx_loader::ModelConfig = serde_json::from_str(json).unwrap();
    let value: serde_json::Value = serde_json::from_str(json).unwrap();
    Qwen4ExpConfig::from_model_config(&cfg, None, value.get("text_config")).unwrap()
}

#[test]
fn layout_uses_consecutive_primes_and_contiguous_offsets() {
    let hasher = PleHasher::new(&fixture(), 0).unwrap();
    let layout = hasher.layout();
    assert_eq!(layout.vocab_sizes, [101, 103, 107, 109]);
    assert_eq!(layout.offsets, [0, 101, 204, 311]);
    assert_eq!(layout.rows, 420);
    assert_eq!(hasher.padded_rows(128).unwrap(), 512);
}

#[test]
fn eos_resets_ngram_context_without_crossing_segments() {
    let hasher = PleHasher::new(&fixture(), 0).unwrap();
    let before = hasher.row_ids(&[vec![10, 11, 2, 20]]).unwrap();
    assert_eq!(
        before[0],
        [
            [57, 197, 222, 410],
            [28, 139, 297, 375],
            [54, 134, 287, 355],
            [11, 195, 220, 346],
        ]
    );
    let reset = hasher.row_ids(&[vec![2, 20]]).unwrap();
    assert_eq!(before[0][3], reset[0][1]);
    assert!(before[0].iter().all(|token_rows| token_rows.len() == 4));
    assert!(before[0].iter().flatten().all(|row| *row < 420));
}

#[test]
fn rolling_history_matches_full_hash_across_chunks_and_eos() {
    let hasher = PleHasher::new(&fixture(), 0).unwrap();
    let tokens = [vec![10, 11, 12, 2, 20, 21], vec![31, 32, 2, 40, 41, 42]];
    let expected = hasher.row_ids(&tokens).unwrap();
    let mut history = tokens.iter().map(|_| vec![2; 2]).collect::<Vec<_>>();
    let first = hasher
        .row_ids_with_history(&[vec![10, 11, 12], vec![31, 32, 2]], &mut history)
        .unwrap();
    let second = hasher
        .row_ids_with_history(&[vec![2, 20, 21], vec![40, 41, 42]], &mut history)
        .unwrap();
    assert_eq!(
        [first[0].as_slice(), second[0].as_slice()].concat(),
        expected[0]
    );
    assert_eq!(
        [first[1].as_slice(), second[1].as_slice()].concat(),
        expected[1]
    );
}

#[test]
fn rolling_history_rejects_malformed_state_without_mutating_it() {
    let hasher = PleHasher::new(&fixture(), 0).unwrap();
    let mut history = vec![vec![2]];
    let before = history.clone();
    assert!(hasher
        .row_ids_with_history(&[vec![10]], &mut history)
        .is_err());
    assert_eq!(history, before);
}
