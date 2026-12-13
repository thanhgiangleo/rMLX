//! Qwen4-Exp text configuration and checkpoint validation.
//!
//! This parser intentionally models the Qwen4 layer schedule and state-bearing
//! features separately from Qwen3.5: four hyper-connection streams, indexed
//! attention, and PLE are not implied by the older hybrid architecture.

#![allow(
    clippy::items_after_statements,
    reason = "the parser keeps local JSON accessors beside the config conversion they serve"
)]

use std::collections::HashMap;

use rmlx_core::error::{Error, Result};
use serde_json::{Map, Value};

use crate::{context::ContextLimits, layers::QuantParams};

/// Parsed configuration for the Qwen4-35B-A3B text decoder.
#[allow(
    clippy::exhaustive_structs,
    reason = "internal architecture config; fields define the complete checkpoint contract"
)]
#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Residual stream width before hyper-connection expansion.
    pub hidden_size: usize,
    /// Number of query heads in full/indexed attention.
    pub num_attention_heads: usize,
    /// Number of key/value heads in full/indexed attention.
    pub num_key_value_heads: usize,
    /// Per-head attention width.
    pub head_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Activation used by the Qwen4 GDN output gate.
    pub output_gate_type: String,
    /// Whether the output head shares embedding weights.
    pub tie_word_embeddings: bool,
    /// Per-layer decoder type, in checkpoint order.
    pub layer_types: Vec<Qwen4LayerType>,
    /// Number of routed experts per layer.
    pub num_experts: usize,
    /// Number of experts selected per token.
    pub num_experts_per_tok: usize,
    /// Whether routed expert weights are renormalized across selected experts.
    pub norm_topk_prob: bool,
    /// Routed expert intermediate width.
    pub moe_intermediate_size: usize,
    /// Shared expert intermediate width.
    pub shared_expert_intermediate_size: usize,
    /// Number of residual hyper-connection streams.
    pub hc_count: usize,
    /// Low-rank width of hyper-connection mixing projections.
    pub hc_lowrank: usize,
    /// GDN value-head count.
    pub linear_num_value_heads: usize,
    /// GDN key-head count.
    pub linear_num_key_heads: usize,
    /// GDN key-head width.
    pub linear_key_head_dim: usize,
    /// GDN value-head width.
    pub linear_value_head_dim: usize,
    /// GDN depthwise-convolution kernel width.
    pub linear_conv_kernel_dim: usize,
    /// QSA indexer query-head count.
    pub indexer_n_heads: usize,
    /// QSA indexer key-head count.
    pub indexer_kv_heads: usize,
    /// QSA indexer head width.
    pub indexer_head_dim: usize,
    /// Number of candidate token positions selected by QSA.
    pub indexer_budget: usize,
    /// Number of token rows represented by each QSA compressed key.
    pub indexer_compress_ratio: usize,
    /// N-gram order used by PLE.
    pub ngram_size: usize,
    /// PLE heads allocated to each n-gram order.
    pub heads_per_ngram: usize,
    /// Base vocabulary size used to derive PLE hash-table sizes.
    pub ngram_vocab_size_base: usize,
    /// Width of each PLE embedding output.
    pub ple_embed_dim: usize,
    /// Divisor used to pad each PLE hash table to checkpoint shape.
    pub ple_vocab_divisor: usize,
    /// Decoder layer IDs carrying PLE, using the checkpoint's 1-based indexing.
    pub ple_layer_ids: Vec<usize>,
    /// PLE depthwise-convolution kernel width.
    pub ple_conv_kernel_size: usize,
    /// PLE hash seed.
    pub seed: u64,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// Number of rotated dimensions per attention head.
    pub rope_dims: usize,
    /// End-of-sequence token IDs; Qwen4 config may provide more than one.
    pub eos_token_ids: Vec<u32>,
    /// Quantization group size default.
    pub quant_group_size: i32,
    /// Quantization bit-width default.
    pub quant_bits: i32,
    /// Quantization mode default.
    pub quant_mode: String,
    /// Tensor-specific quantization overrides.
    pub quant_overrides: HashMap<String, QuantParams>,
    /// Maximum configured context length, if declared.
    pub max_position_embeddings: u32,
    /// Context limit resolved from the checkpoint's trained capacity.
    pub context: ContextLimits,
}

/// Supported Qwen4-Exp decoder layer kinds.
#[allow(clippy::exhaustive_enums, reason = "closed internal layer schedule")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerType {
    /// Gated DeltaNet / linear attention.
    LinearAttention,
    /// Full or indexed sparse attention (both use the QSA indexer in Qwen4).
    FullAttention,
}

impl Qwen4ExpConfig {
    /// Parse Qwen4 configuration using the raw JSON maps supplied by the loader.
    ///
    /// `raw_text_config` is required for nested multimodal checkpoints; when it
    /// is absent the parser uses the top-level config extras for text-only files.
    #[allow(
        clippy::too_many_lines,
        reason = "one cohesive conversion of the nested checkpoint config into its validated architecture contract"
    )]
    pub fn from_model_config(
        cfg: &rmlx_loader::ModelConfig,
        raw_quant: Option<&Value>,
        raw_text_config: Option<&Value>,
    ) -> Result<Self> {
        let e: &Map<String, Value> = raw_text_config
            .and_then(Value::as_object)
            .unwrap_or(&cfg.extras);

        fn required(e: &Map<String, Value>, key: &str) -> Result<usize> {
            e.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| Error::Config(format!("qwen4_exp: missing or invalid {key}")))
        }
        fn optional(e: &Map<String, Value>, key: &str, default: usize) -> usize {
            e.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(default)
        }

        let hidden_size = required(e, "hidden_size")?;
        let num_hidden_layers = required(e, "num_hidden_layers")?;
        let num_attention_heads = required(e, "num_attention_heads")?;
        let num_key_value_heads = required(e, "num_key_value_heads")?;
        let head_dim = optional(e, "head_dim", hidden_size / num_attention_heads);
        let vocab_size = required(e, "vocab_size")?;
        let rms_norm_eps = e
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let output_gate_type = e
            .get("output_gate_type")
            .and_then(Value::as_str)
            .or_else(|| e.get("hidden_act").and_then(Value::as_str))
            .unwrap_or("silu")
            .to_owned();
        if !matches!(output_gate_type.as_str(), "silu" | "sigmoid") {
            return Err(Error::Config(format!(
                "qwen4_exp: unsupported output_gate_type {output_gate_type:?}"
            )));
        }

        let layer_types = if let Some(types_value) = e.get("layer_types") {
            let types = types_value
                .as_array()
                .ok_or_else(|| Error::Config("qwen4_exp: layer_types must be an array".into()))?;
            types
                .iter()
                .enumerate()
                .map(|(i, v)| match v.as_str() {
                    Some("linear_attention") => Ok(Qwen4LayerType::LinearAttention),
                    Some("full_attention" | "indexed_attention") => {
                        Ok(Qwen4LayerType::FullAttention)
                    }
                    Some(other) => Err(Error::Config(format!(
                        "qwen4_exp: unsupported layer_types[{i}]={other:?}"
                    ))),
                    None => Err(Error::Config(format!(
                        "qwen4_exp: layer_types[{i}] must be a string"
                    ))),
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let interval = optional(e, "full_attention_interval", 4);
            if interval == 0 {
                return Err(Error::Config(
                    "qwen4_exp: full_attention_interval must be > 0".into(),
                ));
            }
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        Qwen4LayerType::FullAttention
                    } else {
                        Qwen4LayerType::LinearAttention
                    }
                })
                .collect()
        };
        if layer_types.len() != num_hidden_layers {
            return Err(Error::Config(format!(
                "qwen4_exp: layer_types has {} entries for {num_hidden_layers} layers",
                layer_types.len()
            )));
        }

        let num_experts = required(e, "num_experts")?;
        let num_experts_per_tok = required(e, "num_experts_per_tok")?;
        if num_experts_per_tok > num_experts {
            return Err(Error::Config(format!(
                "qwen4_exp: num_experts_per_tok ({num_experts_per_tok}) exceeds num_experts ({num_experts})"
            )));
        }
        let moe_intermediate_size = required(e, "moe_intermediate_size")?;
        let shared_expert_intermediate_size = required(e, "shared_expert_intermediate_size")?;

        let ple_layer_ids = e
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map(|ids| {
                ids.iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .filter(|&n| n > 0 && n <= num_hidden_layers)
                            .ok_or_else(|| {
                                Error::Config(format!(
                                    "qwen4_exp: ple_layer_ids must be 1-based layer IDs in 1..={num_hidden_layers}"
                                ))
                            })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        if ple_layer_ids
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != ple_layer_ids.len()
        {
            return Err(Error::Config(
                "qwen4_exp: ple_layer_ids contains duplicates".into(),
            ));
        }

        let rope = e.get("rope_parameters").and_then(Value::as_object);
        let rope_theta = rope
            .and_then(|m| m.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0) as f32;
        let partial_rotary_factor = rope
            .and_then(|m| m.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        if !(0.0..=1.0).contains(&partial_rotary_factor) {
            return Err(Error::Config(
                "qwen4_exp: partial_rotary_factor must be in [0, 1]".into(),
            ));
        }
        let rope_dims = (head_dim as f64 * partial_rotary_factor).round() as usize;

        let (quant_group_size, quant_bits, quant_mode, quant_overrides) =
            extract_quant(cfg, raw_quant);
        let max_position_embeddings = e
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| cfg.text_config.as_ref()?.max_position_embeddings)
            .unwrap_or(0);
        let eos_value = e
            .get("eos_token_id")
            .or_else(|| cfg.extras.get("eos_token_id"));
        let eos_token_ids = match eos_value {
            Some(Value::Number(n)) => n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .into_iter()
                .collect(),
            Some(Value::Array(ids)) => ids
                .iter()
                .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect(),
            _ => Vec::new(),
        };

        let context_limit = i32::try_from(max_position_embeddings).map_err(|_| {
            Error::Config("qwen4_exp: max_position_embeddings exceeds i32 context support".into())
        })?;
        let context = ContextLimits::trained_only(context_limit);
        let parsed = Self {
            num_hidden_layers,
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            output_gate_type,
            tie_word_embeddings: e
                .get("tie_word_embeddings")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            layer_types,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob: e
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            moe_intermediate_size,
            shared_expert_intermediate_size,
            hc_count: required(e, "hc_count")?,
            hc_lowrank: optional(e, "hc_lowrank", 256),
            linear_num_value_heads: required(e, "linear_num_value_heads")?,
            linear_num_key_heads: required(e, "linear_num_key_heads")?,
            linear_key_head_dim: required(e, "linear_key_head_dim")?,
            linear_value_head_dim: required(e, "linear_value_head_dim")?,
            linear_conv_kernel_dim: optional(e, "linear_conv_kernel_dim", 4),
            indexer_n_heads: optional(e, "indexer_n_heads", 4),
            indexer_kv_heads: optional(e, "indexer_kv_heads", 1),
            indexer_head_dim: optional(e, "indexer_head_dim", 256),
            indexer_budget: optional(e, "indexer_budget", 2048),
            indexer_compress_ratio: optional(e, "indexer_compress_ratio", 4),
            ngram_size: optional(e, "ngram_size", 3),
            heads_per_ngram: optional(e, "heads_per_ngram", 8),
            ngram_vocab_size_base: optional(e, "ngram_vocab_size_base", 10_000_000),
            ple_embed_dim: optional(e, "ple_embed_dim", hidden_size),
            ple_vocab_divisor: optional(e, "make_ngram_vocab_size_divisible_by", 512),
            ple_layer_ids,
            ple_conv_kernel_size: optional(e, "ple_conv_kernel_size", 4),
            seed: e.get("seed").and_then(Value::as_u64).unwrap_or(1234),
            rope_theta,
            rope_dims,
            eos_token_ids,
            quant_group_size,
            quant_bits,
            quant_mode,
            quant_overrides,
            max_position_embeddings,
            context,
        };
        parsed.validate()?;
        Ok(parsed)
    }

    fn validate(&self) -> Result<()> {
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::Config(
                "qwen4_exp: attention heads must be divisible by KV heads".into(),
            ));
        }
        if self.head_dim == 0 || self.rope_dims == 0 || self.rope_dims > self.head_dim {
            return Err(Error::Config(
                "qwen4_exp: attention head and rotary dimensions are invalid".into(),
            ));
        }
        if !self.rope_dims.is_multiple_of(2) {
            return Err(Error::Config(
                "qwen4_exp: rotary dimension must be even".into(),
            ));
        }
        if self.linear_num_key_heads == 0
            || self.linear_num_value_heads == 0
            || !self
                .linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads)
            || self.linear_key_head_dim == 0
            || self.linear_value_head_dim == 0
        {
            return Err(Error::Config(
                "qwen4_exp: GDN head counts/dimensions are invalid".into(),
            ));
        }
        if self.indexer_n_heads == 0
            || self.indexer_kv_heads == 0
            || !self.indexer_n_heads.is_multiple_of(self.indexer_kv_heads)
            || self.indexer_head_dim == 0
        {
            return Err(Error::Config(
                "qwen4_exp: QSA indexer head counts/dimensions are invalid".into(),
            ));
        }
        if self.hc_count < 2 || self.hc_lowrank == 0 {
            return Err(Error::Config(
                "qwen4_exp: hyper-connection dimensions are invalid".into(),
            ));
        }
        if self.indexer_compress_ratio == 0
            || self.indexer_budget < self.indexer_compress_ratio
            || !self
                .indexer_budget
                .is_multiple_of(self.indexer_compress_ratio)
        {
            return Err(Error::Config(
                "qwen4_exp: indexer_budget must be a positive multiple of compress_ratio".into(),
            ));
        }
        if self.ple_vocab_divisor == 0 {
            return Err(Error::Config(
                "qwen4_exp: make_ngram_vocab_size_divisible_by must be > 0".into(),
            ));
        }
        if self.ngram_size < 2 || self.heads_per_ngram == 0 {
            return Err(Error::Config(
                "qwen4_exp: invalid PLE n-gram dimensions".into(),
            ));
        }
        if !self
            .ple_embed_dim
            .is_multiple_of((self.ngram_size - 1) * self.heads_per_ngram)
        {
            return Err(Error::Config(
                "qwen4_exp: ple_embed_dim must divide evenly across n-gram heads".into(),
            ));
        }
        if self.linear_conv_kernel_dim < 2 || self.ple_conv_kernel_size == 0 {
            return Err(Error::Config(
                "qwen4_exp: invalid convolution dimensions".into(),
            ));
        }
        Ok(())
    }
}

fn extract_quant(
    cfg: &rmlx_loader::ModelConfig,
    raw_quant: Option<&Value>,
) -> (i32, i32, String, HashMap<String, QuantParams>) {
    let (group_size, bits, mode) =
        cfg.quantization
            .as_ref()
            .map_or((64, 8, "affine".to_owned()), |q| {
                (
                    q.group_size as i32,
                    i32::from(q.bits),
                    q.mode_or_default().to_owned(),
                )
            });
    let mut overrides = HashMap::new();
    if let Some(obj) = raw_quant.and_then(Value::as_object) {
        for (name, value) in obj {
            if matches!(
                name.as_str(),
                "group_size" | "bits" | "mode" | "tensor_overrides"
            ) {
                continue;
            }
            let Some(v) = value.as_object() else { continue };
            overrides.insert(
                name.clone(),
                QuantParams {
                    group_size: v
                        .get("group_size")
                        .and_then(Value::as_i64)
                        .unwrap_or(i64::from(group_size)) as i32,
                    bits: v
                        .get("bits")
                        .and_then(Value::as_i64)
                        .unwrap_or(i64::from(bits)) as i32,
                    mode: v
                        .get("mode")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                },
            );
        }
    }
    (group_size, bits, mode, overrides)
}
