use super::{Qwen4ExpConfig, Qwen4LayerType};

#[allow(clippy::unwrap_used, reason = "inline JSON fixture should fail loudly")]
fn parse(json: &str) -> Qwen4ExpConfig {
    let cfg: rmlx_loader::ModelConfig = serde_json::from_str(json).unwrap();
    let value: serde_json::Value = serde_json::from_str(json).unwrap();
    Qwen4ExpConfig::from_model_config(&cfg, value.get("quantization"), value.get("text_config"))
        .unwrap()
}

#[test]
fn parses_qwen4_exp_text_config_and_tensor_quant_overrides() {
    let cfg = parse(
        r#"{
      "architectures":["Qwen4MoeForConditionalGeneration"],
      "quantization":{"group_size":64,"bits":4,"mode":"affine","model.layers.1.mlp.switch_mlp.down_proj":{"group_size":64,"bits":5,"mode":"affine"}},
      "text_config":{
        "num_hidden_layers":4,"hidden_size":256,"num_attention_heads":4,"num_key_value_heads":2,
        "head_dim":64,"vocab_size":1024,"rms_norm_eps":1e-6,"num_experts":8,
        "num_experts_per_tok":2,"moe_intermediate_size":128,"shared_expert_intermediate_size":64,
        "hc_count":4,"hc_lowrank":32,"linear_num_value_heads":8,"linear_num_key_heads":4,
        "linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,
        "indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":64,
        "indexer_budget":16,"indexer_compress_ratio":4,"ngram_size":3,"heads_per_ngram":8,
        "ngram_vocab_size_base":10000,"ple_embed_dim":256,"ple_layer_ids":[2],
        "ple_conv_kernel_size":4,"layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention"],
        "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25},"eos_token_id":[2,3]
      }
    }"#,
    );

    assert_eq!(cfg.output_gate_type, "silu");
    assert!(
        cfg.norm_topk_prob,
        "Qwen4 config defaults to normalized top-k routing"
    );
    assert_eq!(cfg.layer_types[3], Qwen4LayerType::FullAttention);
    assert_eq!(cfg.ple_layer_ids, [2]);
    assert_eq!(cfg.rope_dims, 16);
    assert_eq!(cfg.eos_token_ids, [2, 3]);
    assert_eq!(cfg.quant_group_size, 64);
    assert_eq!(cfg.quant_bits, 4);
    let override_ = cfg
        .quant_overrides
        .get("model.layers.1.mlp.switch_mlp.down_proj")
        .unwrap();
    assert_eq!(override_.bits, 5);
}

#[test]
fn rejects_layer_schedule_mismatch() {
    let json = r#"{
      "architectures":["Qwen4MoeForConditionalGeneration"],
      "text_config":{"num_hidden_layers":2,"hidden_size":8,"num_attention_heads":2,
        "num_key_value_heads":1,"vocab_size":32,"num_experts":2,"num_experts_per_tok":1,
        "moe_intermediate_size":8,"shared_expert_intermediate_size":8,"hc_count":2,
        "linear_num_value_heads":2,"linear_num_key_heads":1,"linear_key_head_dim":4,
        "linear_value_head_dim":4,"layer_types":["linear_attention"]}
    }"#;
    let cfg: rmlx_loader::ModelConfig = serde_json::from_str(json).unwrap();
    let value: serde_json::Value = serde_json::from_str(json).unwrap();
    let err = Qwen4ExpConfig::from_model_config(&cfg, None, value.get("text_config")).unwrap_err();
    assert!(err
        .to_string()
        .contains("layer_types has 1 entries for 2 layers"));
}

#[test]
fn parses_supported_qwen4_output_gate_and_rejects_unknown_activation() {
    let base = r#"{
      "architectures":["Qwen4MoeForConditionalGeneration"],
      "text_config":{"num_hidden_layers":1,"hidden_size":8,"num_attention_heads":2,
        "num_key_value_heads":1,"vocab_size":32,"num_experts":2,"num_experts_per_tok":1,
        "moe_intermediate_size":8,"shared_expert_intermediate_size":8,"hc_count":2,
        "linear_num_value_heads":2,"linear_num_key_heads":1,"linear_key_head_dim":4,
        "linear_value_head_dim":4,"heads_per_ngram":2,"layer_types":["linear_attention"],"output_gate_type":"sigmoid"}
    }"#;
    let cfg = parse(base);
    assert_eq!(cfg.output_gate_type, "sigmoid");

    let invalid = base.replace("sigmoid", "gelu");
    let model_cfg: rmlx_loader::ModelConfig = serde_json::from_str(&invalid).unwrap();
    let value: serde_json::Value = serde_json::from_str(&invalid).unwrap();
    let err =
        Qwen4ExpConfig::from_model_config(&model_cfg, None, value.get("text_config")).unwrap_err();
    assert!(err.to_string().contains("unsupported output_gate_type"));
}

#[test]
fn rejects_invalid_gdn_and_indexer_head_geometry() {
    let base = r#"{
      "architectures":["Qwen4MoeForConditionalGeneration"],
      "text_config":{"num_hidden_layers":1,"hidden_size":8,"num_attention_heads":2,
        "num_key_value_heads":1,"head_dim":4,"vocab_size":32,"num_experts":2,
        "num_experts_per_tok":1,"moe_intermediate_size":8,
        "shared_expert_intermediate_size":8,"hc_count":2,"linear_num_value_heads":2,
        "linear_num_key_heads":1,"linear_key_head_dim":4,"linear_value_head_dim":4,
        "indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":8,
        "indexer_budget":8,"indexer_compress_ratio":4,"layer_types":["linear_attention"]}
    }"#;
    for (source, needle) in [
        (
            base.replace("\"linear_num_key_heads\":1", "\"linear_num_key_heads\":3"),
            "GDN head counts/dimensions",
        ),
        (
            base.replace("\"indexer_kv_heads\":1", "\"indexer_kv_heads\":3"),
            "QSA indexer head counts/dimensions",
        ),
    ] {
        let model_cfg: rmlx_loader::ModelConfig = serde_json::from_str(&source).unwrap();
        let value: serde_json::Value = serde_json::from_str(&source).unwrap();
        let err = Qwen4ExpConfig::from_model_config(&model_cfg, None, value.get("text_config"))
            .unwrap_err();
        assert!(err.to_string().contains(needle), "{err}");
    }
}

#[test]
#[ignore = "requires the local Qwen4-35B-A3B MLX checkpoint fixture"]
fn parses_real_qwen4_fixture_config_without_loading_model_weights() {
    let path = std::env::var_os("QWEN4_CONFIG_FIXTURE")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_CONFIG_FIXTURE to the checkpoint config.json");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read Qwen4 config.json"))
            .expect("parse Qwen4 config.json");
    let model: rmlx_loader::ModelConfig =
        serde_json::from_value(raw.clone()).expect("deserialize loader config");
    let config =
        Qwen4ExpConfig::from_model_config(&model, raw.get("quantization"), raw.get("text_config"))
            .expect("validate Qwen4 config");

    assert_eq!(config.num_hidden_layers, 40);
    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.vocab_size, 248_320);
    assert_eq!(config.layer_types.len(), 40);
    assert_eq!(
        config
            .layer_types
            .iter()
            .filter(|kind| **kind == Qwen4LayerType::LinearAttention)
            .count(),
        30
    );
    assert_eq!(
        config
            .layer_types
            .iter()
            .filter(|kind| **kind == Qwen4LayerType::FullAttention)
            .count(),
        10
    );

    // Preserve the checkpoint's intentional precision-by-role policy instead
    // of collapsing its per-tensor quantization to the global 4-bit default.
    assert_eq!(config.quant_bits, 4);
    let role_bits = |name: &str| {
        config
            .quant_overrides
            .get(name)
            .unwrap_or_else(|| panic!("missing real-checkpoint quantization override: {name}"))
            .bits
    };
    assert_eq!(role_bits("model.layers.0.mlp.switch_mlp.gate_proj"), 4);
    assert_eq!(role_bits("model.layers.0.mlp.switch_mlp.down_proj"), 5);
    assert_eq!(role_bits("model.layers.0.mlp.shared_expert.gate_proj"), 8);
    assert_eq!(role_bits("model.layers.0.linear_attn.in_proj_qkv"), 8);
    assert_eq!(role_bits("model.layers.3.self_attn.q_proj"), 8);
    assert_eq!(role_bits("model.layers.1.ple.key_proj"), 8);
    assert_eq!(
        role_bits("model.layers.1.ple.ple_embedding.ngram_embedding.shards.0"),
        4
    );
    assert_eq!(role_bits("model.embed_tokens"), 8);
    assert_eq!(role_bits("lm_head"), 8);
}

#[test]
#[ignore = "requires the local Qwen4-35B-A3B MLX checkpoint fixture"]
fn qwen4_fixture_index_has_text_only_decoder_tensor_contract() {
    let root = std::env::var_os("QWEN4_CONFIG_FIXTURE")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_CONFIG_FIXTURE to the checkpoint config.json");
    let index_path = root.with_file_name("model.safetensors.index.json");
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(index_path).expect("read safetensors index"))
            .expect("parse safetensors index");
    let weight_map = raw
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .expect("weight_map object");

    for tensor in [
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.0.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "language_model.model.layers.3.self_attn.q_proj.weight",
        "language_model.model.layers.1.ple.conv1d.weight",
        "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
        "language_model.lm_head.weight",
    ] {
        assert!(weight_map.contains_key(tensor), "missing tensor {tensor}");
    }
    let ple_rows = weight_map
        .keys()
        .filter(|name| {
            name.starts_with(
                "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.",
            ) && name.ends_with(".weight")
        })
        .count();
    assert_eq!(ple_rows, 128, "expected all 128 PLE row shards");
}
