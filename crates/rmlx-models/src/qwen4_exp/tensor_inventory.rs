//! Weights-free contract checks for the Qwen4 text tensor namespace.
//!
//! Run this against the safetensors index before mapping/dequantizing the full
//! model. It ensures the checkpoint's layer schedule and Qwen4-specific HC,
//! QSA/GDN, MoE, and PLE tensor families agree with the parsed config.

use std::collections::{BTreeSet, HashMap, HashSet};

use rmlx_core::error::{Error, Result};

use super::config::{Qwen4ExpConfig, Qwen4LayerType};

const PLE_SHARD_MARKER: &str = ".ple.ple_embedding.ngram_embedding.shards.";

/// Validate names referenced by the text-only Qwen4 loader.
///
/// `names` is the set of tensor names from `model.safetensors.index.json`;
/// unrelated tensors (vision and MTP, for example) are intentionally ignored.
pub(super) fn validate_text_tensor_inventory(
    config: &Qwen4ExpConfig,
    prefix: &str,
    names: &HashSet<String>,
) -> Result<()> {
    if prefix.is_empty() {
        return Err(Error::Config("qwen4_exp: empty tensor prefix".into()));
    }

    let mut required = vec![
        format!("{prefix}.embed_tokens.weight"),
        format!("{prefix}.hyper_connection_mixer.hc_norm.weight"),
        format!("{prefix}.hyper_connection_mixer.input_mix_weight_down.weight"),
        format!("{prefix}.hyper_connection_mixer.input_mix_weight_up.weight"),
    ];
    if !config.tie_word_embeddings {
        required.push("language_model.lm_head.weight".to_owned());
    }

    for (i, layer_type) in config.layer_types.iter().enumerate() {
        let layer = format!("{prefix}.layers.{i}");
        for mixer in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for leaf in [
                "hc_norm.weight",
                "input_mix_weight_down.weight",
                "input_mix_weight_up.weight",
                "block_inject_weight.weight",
            ] {
                required.push(format!("{layer}.{mixer}.{leaf}"));
            }
        }

        match layer_type {
            Qwen4LayerType::LinearAttention => {
                for projection in [
                    "in_proj_qkv",
                    "in_proj_z",
                    "in_proj_b",
                    "in_proj_a",
                    "out_proj",
                ] {
                    required.push(format!("{layer}.linear_attn.{projection}.weight"));
                }
                required.extend([
                    format!("{layer}.linear_attn.conv1d.weight"),
                    format!("{layer}.linear_attn.norm.weight"),
                    format!("{layer}.linear_attn.A_log"),
                    format!("{layer}.linear_attn.dt_bias"),
                ]);
            }
            Qwen4LayerType::FullAttention => {
                for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    required.push(format!("{layer}.self_attn.{projection}.weight"));
                }
                for norm in ["q_norm", "k_norm"] {
                    required.push(format!("{layer}.self_attn.{norm}.weight"));
                }
                required.push(format!("{layer}.self_attn.indexer.index_qk_proj.weight"));
                for norm in ["q_layernorm", "k_layernorm"] {
                    required.push(format!("{layer}.self_attn.indexer.{norm}.weight"));
                }
            }
        }

        required.extend([
            format!("{layer}.mlp.gate.weight"),
            format!("{layer}.mlp.switch_mlp.gate_proj.weight"),
            format!("{layer}.mlp.switch_mlp.up_proj.weight"),
            format!("{layer}.mlp.switch_mlp.down_proj.weight"),
            format!("{layer}.mlp.shared_expert.gate_proj.weight"),
            format!("{layer}.mlp.shared_expert.up_proj.weight"),
            format!("{layer}.mlp.shared_expert.down_proj.weight"),
            format!("{layer}.mlp.shared_expert_gate.weight"),
        ]);
    }

    let missing: Vec<_> = required
        .into_iter()
        .filter(|name| !names.contains(name))
        .collect();
    if !missing.is_empty() {
        return Err(Error::Loader(format!(
            "Qwen4 text checkpoint is missing required tensors: {}",
            missing.join(", ")
        )));
    }

    for &layer_id in &config.ple_layer_ids {
        let layer = format!("{prefix}.layers.{}", layer_id - 1);
        let required_ple = [
            "conv1d.weight",
            "key_proj.weight",
            "value_proj.weight",
            "norm_key.weight",
            "norm_query.weight",
            "norm_conv.weight",
        ];
        for leaf in required_ple {
            let name = format!("{layer}.ple.{leaf}");
            if !names.contains(&name) {
                return Err(Error::Loader(format!(
                    "Qwen4 PLE layer {layer_id} is missing tensor {name}"
                )));
            }
        }
        let marker = format!("{layer}{PLE_SHARD_MARKER}");
        let mut components = BTreeSet::new();
        for name in names.iter().filter(|name| name.starts_with(&marker)) {
            let Some((id, component)) = name[marker.len()..].split_once('.') else {
                continue;
            };
            if let Ok(id) = id.parse::<usize>() {
                components.insert((id, component.to_owned()));
            }
        }
        if components.is_empty() {
            return Err(Error::Loader(format!(
                "Qwen4 PLE layer {layer_id} has no n-gram embedding shards"
            )));
        }
        let shard_count = components.iter().map(|(id, _)| id + 1).max().unwrap_or(0);
        for id in 0..shard_count {
            for component in ["weight", "scales", "biases"] {
                if !components.contains(&(id, component.to_owned())) {
                    return Err(Error::Loader(format!(
                        "Qwen4 PLE layer {layer_id} shard {id} is missing {component}"
                    )));
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[path = "tensor_inventory_tests.rs"]
mod tests;

/// Validate matrix and normalization dimensions for the decoder's main paths.
///
/// Quantized matrices are stored packed in U32 columns; logical input width is
/// derived from the tensor-role override (or config default), not guessed from
/// the layer's output width.
#[allow(
    clippy::indexing_slicing,
    reason = "matrix rank is validated before fixed-axis shape access"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive shape-contract audit for the configured Qwen4 text stack"
)]
pub(super) fn validate_text_tensor_shapes(
    config: &Qwen4ExpConfig,
    prefix: &str,
    shapes: &HashMap<String, Vec<usize>>,
    dtypes: &HashMap<String, safetensors::Dtype>,
) -> Result<()> {
    let stream = config.hc_count * config.hidden_size;
    let linear = |name: &str, out: usize, input: usize| -> Result<()> {
        let shape = shapes
            .get(name)
            .ok_or_else(|| Error::Loader(format!("Qwen4 shape metadata missing for {name}")))?;
        if shape.len() != 2 || shape[0] != out {
            return Err(Error::Loader(format!(
                "Qwen4 tensor {name} expected matrix [{out}, {input}], got {shape:?}"
            )));
        }
        let dtype = dtypes
            .get(name)
            .ok_or_else(|| Error::Loader(format!("Qwen4 dtype metadata missing for {name}")))?;
        let logical_input = if *dtype == safetensors::Dtype::U32 {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            let role = base.strip_prefix("language_model.").unwrap_or(base);
            let bits = config
                .quant_overrides
                .get(role)
                .map_or(config.quant_bits, |params| params.bits);
            let bits = usize::try_from(bits)
                .ok()
                .filter(|bits| *bits > 0 && *bits <= 32)
                .ok_or_else(|| Error::Config(format!("Qwen4 tensor {name} has invalid bits")))?;
            let packed_bits = shape[1]
                .checked_mul(32)
                .ok_or_else(|| Error::Loader(format!("Qwen4 packed width overflow for {name}")))?;
            if packed_bits % bits != 0 {
                return Err(Error::Loader(format!(
                    "Qwen4 tensor {name} packed width {} is not divisible by {bits} bits",
                    shape[1]
                )));
            }
            packed_bits / bits
        } else {
            shape[1]
        };
        if logical_input != input {
            return Err(Error::Loader(format!(
                "Qwen4 tensor {name} expected logical input width {input}, got {logical_input} (stored shape {shape:?}, dtype {dtype:?})"
            )));
        }
        Ok(())
    };
    let vector = |name: &str, width: usize| -> Result<()> {
        let shape = shapes
            .get(name)
            .ok_or_else(|| Error::Loader(format!("Qwen4 shape metadata missing for {name}")))?;
        if shape.as_slice() != [width] {
            return Err(Error::Loader(format!(
                "Qwen4 tensor {name} expected vector [{width}], got {shape:?}"
            )));
        }
        Ok(())
    };

    linear(
        &format!("{prefix}.embed_tokens.weight"),
        config.vocab_size,
        config.hidden_size,
    )?;
    if !config.tie_word_embeddings {
        linear(
            "language_model.lm_head.weight",
            config.vocab_size,
            config.hidden_size,
        )?;
    }

    let mixer = format!("{prefix}.hyper_connection_mixer");
    vector(&format!("{mixer}.hc_norm.weight"), stream)?;
    linear(
        &format!("{mixer}.input_mix_weight_down.weight"),
        config.hc_lowrank,
        stream,
    )?;
    linear(
        &format!("{mixer}.input_mix_weight_up.weight"),
        stream,
        config.hc_lowrank,
    )?;

    let key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
    let value_dim = config.linear_num_value_heads * config.linear_value_head_dim;
    let qkv_dim = 2 * key_dim + value_dim;
    for (i, layer_type) in config.layer_types.iter().enumerate() {
        let layer = format!("{prefix}.layers.{i}");
        for mixer in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let base = format!("{layer}.{mixer}");
            vector(&format!("{base}.hc_norm.weight"), stream)?;
            linear(
                &format!("{base}.input_mix_weight_down.weight"),
                config.hc_lowrank,
                stream,
            )?;
            linear(
                &format!("{base}.input_mix_weight_up.weight"),
                stream,
                config.hc_lowrank,
            )?;
            linear(
                &format!("{base}.block_inject_weight.weight"),
                config.hc_count,
                stream,
            )?;
        }

        match layer_type {
            Qwen4LayerType::LinearAttention => {
                let base = format!("{layer}.linear_attn");
                linear(
                    &format!("{base}.in_proj_qkv.weight"),
                    qkv_dim,
                    config.hidden_size,
                )?;
                linear(
                    &format!("{base}.in_proj_z.weight"),
                    value_dim,
                    config.hidden_size,
                )?;
                for projection in ["in_proj_b", "in_proj_a"] {
                    linear(
                        &format!("{base}.{projection}.weight"),
                        config.linear_num_value_heads,
                        config.hidden_size,
                    )?;
                }
                linear(
                    &format!("{base}.out_proj.weight"),
                    config.hidden_size,
                    value_dim,
                )?;
                vector(&format!("{base}.norm.weight"), config.linear_value_head_dim)?;
            }
            Qwen4LayerType::FullAttention => {
                let base = format!("{layer}.self_attn");
                let query_dim = config.num_attention_heads * config.head_dim;
                let kv_dim = config.num_key_value_heads * config.head_dim;
                linear(
                    &format!("{base}.q_proj.weight"),
                    query_dim * 2,
                    config.hidden_size,
                )?;
                for projection in ["k_proj", "v_proj"] {
                    linear(
                        &format!("{base}.{projection}.weight"),
                        kv_dim,
                        config.hidden_size,
                    )?;
                }
                linear(
                    &format!("{base}.o_proj.weight"),
                    config.hidden_size,
                    query_dim,
                )?;
                vector(&format!("{base}.q_norm.weight"), config.head_dim)?;
                vector(&format!("{base}.k_norm.weight"), config.head_dim)?;
                let indexer = format!("{base}.indexer");
                linear(
                    &format!("{indexer}.index_qk_proj.weight"),
                    (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim,
                    config.hidden_size,
                )?;
                vector(
                    &format!("{indexer}.q_layernorm.weight"),
                    config.indexer_head_dim,
                )?;
                vector(
                    &format!("{indexer}.k_layernorm.weight"),
                    config.indexer_head_dim,
                )?;
            }
        }

        if config.ple_layer_ids.contains(&(i + 1)) {
            let base = format!("{layer}.ple");
            vector(&format!("{base}.norm_key.weight"), stream)?;
            vector(&format!("{base}.norm_query.weight"), stream)?;
            vector(&format!("{base}.norm_conv.weight"), stream)?;
            linear(
                &format!("{base}.key_proj.weight"),
                stream,
                config.ple_embed_dim,
            )?;
            linear(
                &format!("{base}.value_proj.weight"),
                config.hidden_size,
                config.ple_embed_dim,
            )?;
        }
    }
    Ok(())
}
