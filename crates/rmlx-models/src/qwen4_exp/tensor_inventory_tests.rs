use std::collections::{HashMap, HashSet};

use super::{validate_text_tensor_inventory, validate_text_tensor_shapes};
use crate::qwen4_exp::{validate_checkpoint, Qwen4ExpConfig};

#[test]
#[ignore = "requires the local Qwen4-35B-A3B MLX checkpoint fixture"]
fn real_checkpoint_satisfies_the_qwen4_text_tensor_contract() {
    let config_path = std::env::var_os("QWEN4_CONFIG_FIXTURE")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_CONFIG_FIXTURE to the checkpoint config.json");
    let model_dir = config_path.parent().expect("config has model directory");
    let config_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config_path).expect("read Qwen4 config.json"))
            .expect("parse Qwen4 config.json");
    let model_config: rmlx_loader::ModelConfig =
        serde_json::from_value(config_json.clone()).expect("deserialize model config");
    let config = Qwen4ExpConfig::from_model_config(
        &model_config,
        config_json.get("quantization"),
        config_json.get("text_config"),
    )
    .expect("validate Qwen4 config");

    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(model_dir.join("model.safetensors.index.json"))
            .expect("read safetensors index"),
    )
    .expect("parse safetensors index");
    let names: HashSet<String> = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .expect("weight_map object")
        .keys()
        .cloned()
        .collect();

    assert!(
        !names.contains("language_model.model.norm.weight"),
        "the target Qwen4 checkpoint has no final RMSNorm tensor"
    );

    let checked =
        validate_checkpoint(model_dir).expect("weights-free checkpoint validation succeeds");
    assert_eq!(checked.layer_types, config.layer_types);
    validate_text_tensor_inventory(&config, "language_model.model", &names)
        .expect("checkpoint text tensors match config layer schedule");

    let shard_index = rmlx_loader::load_shard_index(model_dir).expect("load shard index");
    let shards = rmlx_loader::ShardSet::open(model_dir, &shard_index).expect("open mmap shards");
    let mut shapes = HashMap::with_capacity(shard_index.weight_map.len());
    let mut dtypes = HashMap::with_capacity(shard_index.weight_map.len());
    for (name, filename) in &shard_index.weight_map {
        let tensor = shards
            .get(filename)
            .expect("indexed shard is opened")
            .safetensors()
            .expect("parse tensor shard header")
            .tensor(name)
            .expect("indexed tensor exists in shard header");
        shapes.insert(name.clone(), tensor.shape().to_vec());
        dtypes.insert(name.clone(), tensor.dtype());
    }
    validate_text_tensor_shapes(&config, "language_model.model", &shapes, &dtypes)
        .expect("text projection and HC dimensions match config");
    let q_proj = "language_model.model.layers.3.self_attn.q_proj.weight";
    shapes.insert(q_proj.to_owned(), vec![1, 1]);
    let shape_error =
        validate_text_tensor_shapes(&config, "language_model.model", &shapes, &dtypes)
            .expect_err("incompatible QSA projection shape must be rejected");
    assert!(shape_error.to_string().contains(q_proj));

    let mut missing_one = names;
    missing_one.remove("language_model.model.layers.3.self_attn.indexer.index_qk_proj.weight");
    let error = validate_text_tensor_inventory(&config, "language_model.model", &missing_one)
        .expect_err("missing QSA indexer projection must be rejected");
    assert!(error
        .to_string()
        .contains("self_attn.indexer.index_qk_proj.weight"));
}
