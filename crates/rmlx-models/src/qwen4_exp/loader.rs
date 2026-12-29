//! Native text-decoder loader for Qwen4-Exp MLX checkpoints.

#![allow(
    clippy::too_many_lines,
    reason = "one ordered construction pass preserves the checkpoint's tensor/layer correspondence"
)]
#![allow(
    clippy::indexing_slicing,
    reason = "configuration validation proves the layer schedule and required tensor geometry"
)]

use std::path::Path;

use rmlx_core::error::{Error, Result};
use rmlx_loader::{load_config, load_shard_index, ShardSet};
use rmlx_mlx::{add, scalar_f32, Array, Device};
use tracing::info;

use crate::{
    layers::{Embedding, Linear, QuantParams},
    load_util::{bf16_param, bf16_scales, Weights},
    qwen3_5_moe::{attention::FullAttention, gated_delta_net::GatedDeltaNet, layers::qwen4_linear},
};

use super::{
    config::{Qwen4ExpConfig, Qwen4LayerType},
    decoder::{AttentionBlock, Qwen4DecoderLayer},
    hyper_connection::HyperConnection,
    model::Qwen4ExpText,
    ple::PleHasher,
    ple_layer::Qwen4PleLayer,
    ple_storage::PleMmapTable,
    qsa::{QsaAttention, QsaIndexer},
};

/// Resolve checkpoint quantization overrides across the wrapper prefix used by
/// Qwen4 conditional-generation snapshots. Config overrides are named relative
/// to the text model (`model.layers.*`, `model.embed_tokens`, `lm_head`), while
/// safetensors use `language_model.*` names. Preserve an exact full-name match
/// first, then try the canonical unwrapped text-model name.
fn resolve_qwen4_quant(
    tensor_name: &str,
    has_biases: bool,
    defaults: &QuantParams,
    overrides: &std::collections::HashMap<String, QuantParams>,
) -> Result<QuantParams> {
    if overrides.contains_key(tensor_name) {
        return crate::layers::resolve_quant(tensor_name, has_biases, defaults, overrides);
    }
    let canonical = tensor_name
        .strip_prefix("language_model.")
        .or_else(|| tensor_name.strip_prefix("model.language_model."))
        .unwrap_or(tensor_name);
    crate::layers::resolve_quant(canonical, has_biases, defaults, overrides)
}

#[cfg(test)]
mod quant_override_tests {
    use super::resolve_qwen4_quant;
    use crate::layers::QuantParams;
    use std::collections::HashMap;

    #[test]
    fn resolves_text_role_override_through_language_model_wrapper() {
        let defaults = QuantParams::global(64, 4, "affine");
        let overrides = HashMap::from([
            (
                "model.embed_tokens".to_owned(),
                QuantParams::global(64, 8, "affine"),
            ),
            ("lm_head".to_owned(), QuantParams::global(64, 8, "affine")),
            (
                "model.layers.0.mlp.switch_mlp.down_proj".to_owned(),
                QuantParams::global(64, 5, "affine"),
            ),
        ]);

        for (wrapped, expected_bits) in [
            ("language_model.model.embed_tokens", 8),
            ("language_model.lm_head", 8),
            ("language_model.model.layers.0.mlp.switch_mlp.down_proj", 5),
        ] {
            let resolved = resolve_qwen4_quant(wrapped, false, &defaults, &overrides)
                .expect("resolve wrapped Qwen4 tensor override");
            assert_eq!(resolved.bits, expected_bits, "wrong bits for {wrapped}");
        }
    }
}

/// Load the Qwen4-Exp language decoder from a text-only or multimodal MLX checkpoint.
///
/// When the checkpoint also contains vision or MTP tensors, this loader deliberately
/// loads only `language_model` weights; image/video inputs and MTP are not served.
/// The model exposes fresh full-sequence forward plus experimental cached
/// chunk inference. The PLE table remains mmap-backed; selected rows alone are
/// dequantized.
pub fn load_from_path(model_dir: &Path) -> Result<Qwen4ExpText> {
    let raw = crate::load_util::read_raw_config(model_dir)?;
    // The model implemented here is the text decoder, not the vision encoder or
    // MTP head. Qwen4 conditional-generation checkpoints can still be used for
    // text-only inference: their `text_config` and `language_model.*` tensors are
    // the same decoder contract. `resolve_prefix` below verifies that this decoder
    // is actually present; extra vision/MTP tensors remain unused.
    if raw.get("text_config").is_none() {
        return Err(Error::Model(
            "Qwen4 native rMLX text inference requires text_config in config.json".into(),
        ));
    }
    let raw_config = load_config(model_dir)?;
    let config = Qwen4ExpConfig::from_model_config(
        &raw_config,
        raw.get("quantization"),
        raw.get("text_config"),
    )?;
    let index = load_shard_index(model_dir)?;
    let shards = ShardSet::open(model_dir, &index)?;
    let weights = Weights::new(&shards, &index);
    let prefix = weights.resolve_prefix(
        &["language_model.model", "model.language_model"],
        "embed_tokens.weight",
    )?;
    let defaults = QuantParams::global(
        config.quant_group_size,
        config.quant_bits,
        &config.quant_mode,
    );
    let linear = |base: &str| -> Result<Linear> {
        match weights.linear(base, |has_biases| {
            resolve_qwen4_quant(base, has_biases, &defaults, &config.quant_overrides)
        })? {
            Linear::Plain { weight } => Ok(Linear::Plain { weight }),
            Linear::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
            } => Ok(Linear::Quantized {
                weight,
                scales: bf16_scales(scales)?,
                biases: biases.map(bf16_param).transpose()?,
                group_size,
                bits,
                mode,
            }),
            Linear::Paro { .. } => Err(Error::Model(format!(
                "Qwen4 loader refuses unsupported ParoQuant tensor {base}"
            ))),
        }
    };
    let norm_weight =
        |name: &str| -> Result<Array> { bf16_param(weights.array(&format!("{name}.weight"))?) };

    let embed_tokens = match weights.embedding(&format!("{prefix}.embed_tokens"), |has_biases| {
        resolve_qwen4_quant(
            &format!("{prefix}.embed_tokens"),
            has_biases,
            &defaults,
            &config.quant_overrides,
        )
    })? {
        Embedding::Plain { weight } => Embedding::Plain { weight },
        Embedding::Quantized {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
        } => Embedding::Quantized {
            weight,
            scales: bf16_scales(scales)?,
            biases: biases.map(bf16_param).transpose()?,
            group_size,
            bits,
            mode,
        },
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    let mut ple_ordinal = 0;
    for layer_idx in 0..config.num_hidden_layers {
        let base = format!("{prefix}.layers.{layer_idx}");
        let attention = match config.layer_types[layer_idx] {
            Qwen4LayerType::LinearAttention => {
                let stem = format!("{base}.linear_attn");
                let gdn = GatedDeltaNet::from_qwen4_parts(
                    linear(&format!("{stem}.in_proj_qkv"))?,
                    linear(&format!("{stem}.in_proj_z"))?,
                    linear(&format!("{stem}.in_proj_b"))?,
                    linear(&format!("{stem}.in_proj_a"))?,
                    weights.array(&format!("{stem}.conv1d.weight"))?,
                    weights.array(&format!("{stem}.norm.weight"))?,
                    &weights.array(&format!("{stem}.A_log"))?,
                    &weights.array(&format!("{stem}.dt_bias"))?,
                    linear(&format!("{stem}.out_proj"))?,
                    config.linear_num_key_heads,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                    config.rms_norm_eps,
                    &config.output_gate_type,
                )?;
                AttentionBlock::GatedDelta(gdn)
            }
            Qwen4LayerType::FullAttention => {
                let stem = format!("{base}.self_attn");
                let target = FullAttention::from_parts(
                    qwen4_linear(linear(&format!("{stem}.q_proj"))?)?,
                    qwen4_linear(linear(&format!("{stem}.k_proj"))?)?,
                    qwen4_linear(linear(&format!("{stem}.v_proj"))?)?,
                    qwen4_linear(linear(&format!("{stem}.o_proj"))?)?,
                    qwen4_gamma(&norm_weight(&format!("{stem}.q_norm"))?)?,
                    qwen4_gamma(&norm_weight(&format!("{stem}.k_norm"))?)?,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                    (config.head_dim as f32).powf(-0.5),
                    config.rope_theta,
                    config.rope_dims,
                    config.rms_norm_eps,
                );
                let indexer = QsaIndexer::from_parts(
                    linear(&format!("{stem}.indexer.index_qk_proj"))?,
                    norm_weight(&format!("{stem}.indexer.q_layernorm"))?,
                    norm_weight(&format!("{stem}.indexer.k_layernorm"))?,
                    &config,
                )?;
                AttentionBlock::Qsa(QsaAttention::new(target, indexer))
            }
        };
        let mlp = super::moe::load_block(&format!("{base}.mlp"), &config, &linear)?;
        let attention_hc = load_hyper_connection(
            &weights,
            &linear,
            &format!("{base}.attn_hyper_connection"),
            &config,
            true,
        )?;
        let mlp_hc = load_hyper_connection(
            &weights,
            &linear,
            &format!("{base}.mlp_hyper_connection"),
            &config,
            true,
        )?;
        let ple = if config.ple_layer_ids.contains(&(layer_idx + 1)) {
            let stem = format!("{base}.ple");
            let hasher = PleHasher::new(&config, ple_ordinal)?;
            let heads = hasher.layout().vocab_sizes.len();
            let row_width = config.ple_embed_dim / heads;
            // Warm random-row benchmark: the 2,048-row packed cache reduced
            // payload reads but was ~11% slower at lookup p50 than mmap reads
            // on this host. Keep the cache implementation available for
            // targeted workloads, but do not impose its lock/hash overhead on
            // serving until an end-to-end multi-agent A/B demonstrates reuse.
            let table = PleMmapTable::open(
                model_dir,
                &base,
                0,
                Some(hasher.padded_rows(config.ple_vocab_divisor)?),
                Some(row_width),
            )?;
            let layer = Qwen4PleLayer::new(
                table,
                hasher,
                linear(&format!("{stem}.key_proj"))?,
                linear(&format!("{stem}.value_proj"))?,
                norm_weight(&format!("{stem}.norm_key"))?,
                norm_weight(&format!("{stem}.norm_query"))?,
                norm_weight(&format!("{stem}.norm_conv"))?,
                weights.array(&format!("{stem}.conv1d.weight"))?,
                &config,
            )?;
            ple_ordinal += 1;
            Some(layer)
        } else {
            None
        };
        layers.push(Qwen4DecoderLayer::new(
            attention,
            mlp,
            attention_hc,
            mlp_hc,
            ple,
        ));
    }

    let final_hc = load_hyper_connection(
        &weights,
        &linear,
        &format!("{prefix}.hyper_connection_mixer"),
        &config,
        false,
    )?;
    let lm_head = if config.tie_word_embeddings {
        None
    } else {
        let base = if weights.has("language_model.lm_head.weight")? {
            "language_model.lm_head"
        } else {
            "lm_head"
        };
        Some(linear(base)?)
    };
    info!(
        layers = config.num_hidden_layers,
        ple_layers = ple_ordinal,
        experts = config.num_experts,
        "Qwen4-Exp text checkpoint loaded"
    );
    Ok(Qwen4ExpText::from_parts(
        config,
        embed_tokens,
        layers,
        final_hc,
        lm_head,
    ))
}

/// Effective RMSNorm gamma `1 + w`, kept in F32 like the reference
/// (`_qwen4_rms_norm` computes the whole norm in F32 and casts once at the end);
/// rounding `1 + w` to bf16 first shifts every normalized element.
fn qwen4_gamma(weight: &Array) -> Result<Array> {
    add(
        &weight.astype(rmlx_mlx::Dtype::F32, Device::Cpu)?,
        &scalar_f32(1.0),
        Device::Cpu,
    )
}

fn load_hyper_connection(
    weights: &Weights<'_>,
    linear: &impl Fn(&str) -> Result<Linear>,
    prefix: &str,
    config: &Qwen4ExpConfig,
    inject: bool,
) -> Result<HyperConnection> {
    let norm = bf16_param(weights.array(&format!("{prefix}.hc_norm.weight"))?)?;
    let down = linear(&format!("{prefix}.input_mix_weight_down"))?;
    let up = linear(&format!("{prefix}.input_mix_weight_up"))?;
    if inject {
        Ok(HyperConnection::with_inject(
            norm,
            down,
            up,
            linear(&format!("{prefix}.block_inject_weight"))?,
            config.hc_count,
            config.hidden_size,
            config.hc_lowrank,
            config.rms_norm_eps,
        ))
    } else {
        Ok(HyperConnection::final_mix(
            norm,
            down,
            up,
            config.hc_count,
            config.hidden_size,
            config.hc_lowrank,
            config.rms_norm_eps,
        ))
    }
}

#[cfg(test)]
#[path = "loader_tests.rs"]
mod loader_tests;
