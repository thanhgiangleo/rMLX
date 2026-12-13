//! Weights-free validation entry point for an MLX-format Qwen4-Exp snapshot.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rmlx_core::error::{Error, Result};
use rmlx_loader::{load_config, load_shard_index, ShardSet};

use super::config::Qwen4ExpConfig;
use super::tensor_inventory::{validate_text_tensor_inventory, validate_text_tensor_shapes};

/// Parse the Qwen4 text config and validate its text tensor names and shapes
/// against the safetensors headers, without dequantizing or materializing model
/// weights.
///
/// This is a metadata/schema check only. It does not load the model, run a
/// forward pass, or prove numerical parity. Vision and MTP tensors are
/// intentionally outside this text-only contract.
pub fn validate_checkpoint(model_dir: &Path) -> Result<Qwen4ExpConfig> {
    let model_config = load_config(model_dir)?;
    let arch = model_config.dispatch_arch().unwrap_or("(empty)");
    if arch != "Qwen4MoeForConditionalGeneration" {
        return Err(Error::Model(format!(
            "Qwen4-Exp validator requires Qwen4MoeForConditionalGeneration, got {arch:?}"
        )));
    }
    let raw = crate::load_util::read_raw_config(model_dir)?;
    let raw_quant = raw.get("quantization");
    let raw_text_config = raw.get("text_config");
    let config = Qwen4ExpConfig::from_model_config(&model_config, raw_quant, raw_text_config)?;

    let index = load_shard_index(model_dir)?;
    let names: HashSet<String> = index.weight_map.keys().cloned().collect();
    let prefix = ["language_model.model", "model.language_model"]
        .into_iter()
        .find(|prefix| names.contains(&format!("{prefix}.embed_tokens.weight")))
        .ok_or_else(|| {
            Error::Loader(
                "Qwen4 text checkpoint has no supported embed_tokens tensor prefix".into(),
            )
        })?;
    validate_text_tensor_inventory(&config, prefix, &names)?;

    // Parse only safetensors headers. ShardSet uses read-only mmap; tensor
    // payload pages are not touched until a row/array is requested.
    let shards = ShardSet::open(model_dir, &index)?;
    let mut shapes = HashMap::with_capacity(index.weight_map.len());
    let mut dtypes = HashMap::with_capacity(index.weight_map.len());
    for (name, filename) in &index.weight_map {
        let shard = shards.get(filename).ok_or_else(|| {
            Error::Loader(format!(
                "Qwen4 tensor {name} references unopened shard {filename}"
            ))
        })?;
        let tensors = shard.safetensors()?;
        let tensor = tensors.tensor(name).map_err(|error| {
            Error::Loader(format!(
                "Qwen4 tensor {name} is absent from {filename}: {error}"
            ))
        })?;
        shapes.insert(name.clone(), tensor.shape().to_vec());
        dtypes.insert(name.clone(), tensor.dtype());
    }
    validate_text_tensor_shapes(&config, prefix, &shapes, &dtypes)?;
    Ok(config)
}
