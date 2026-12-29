//! Qwen4 PLE projection, gated-value fusion and short depthwise convolution.
//!
//! The n-gram table itself remains out-of-core: only the rows selected by the
//! current token chunk are dequantized by `PleMmapTable`.

#![allow(
    clippy::indexing_slicing,
    reason = "rank-three tensor shapes are validated before their fixed axes are accessed"
)]

use rmlx_core::error::{Error, Result};
use rmlx_mlx::{
    add, concatenate, conv1d, divide, greater_equal, maximum, multiply, rsqrt, sigmoid, silu, sqrt,
    sum_axis_keepdims, where_cond, zeros, Array, Device, Dtype,
};

use crate::{
    layers::Linear,
    qwen4_exp::{config::Qwen4ExpConfig, ple::PleHasher, ple_storage::PleMmapTable},
};

#[allow(missing_debug_implementations)]
pub(super) struct Qwen4PleLayer {
    table: PleMmapTable,
    hasher: PleHasher,
    key_proj: Linear,
    value_proj: Linear,
    norm_key: Array,
    norm_query: Array,
    norm_conv: Array,
    conv_weight: Array,
    streams: usize,
    hidden: usize,
    embedding_dim: usize,
    ngram_size: usize,
    conv_kernel: usize,
    eps: f32,
}

impl Qwen4PleLayer {
    #[allow(
        clippy::too_many_arguments,
        reason = "constructs the checkpoint's complete per-layer PLE tensor contract"
    )]
    pub(super) fn new(
        table: PleMmapTable,
        hasher: PleHasher,
        key_proj: Linear,
        value_proj: Linear,
        norm_key: Array,
        norm_query: Array,
        norm_conv: Array,
        conv_weight: Array,
        config: &Qwen4ExpConfig,
    ) -> Result<Self> {
        let streams = config.hc_count;
        let hidden = config.hidden_size;
        let embedding_dim = config.ple_embed_dim;
        let expected = (streams * hidden) as i32;
        if table.row_width() * hasher.layout().vocab_sizes.len() != embedding_dim
            || norm_key.shape() != [expected]
            || norm_query.shape() != [expected]
            || norm_conv.shape() != [expected]
            || conv_weight.ndim() != 3
            || conv_weight.shape()[0] != expected
            || conv_weight.shape()[1] != config.ple_conv_kernel_size as i32
            || conv_weight.shape()[2] != 1
            || config.ngram_size == 0
            || config.ple_conv_kernel_size == 0
        {
            return Err(Error::Config(format!(
                "Qwen4 PLE tensor geometry mismatch: table row width {}, heads {}, embedding {}, norms {:?}/{:?}/{:?}, conv {:?}",
                table.row_width(), hasher.layout().vocab_sizes.len(), embedding_dim,
                norm_key.shape(), norm_query.shape(), norm_conv.shape(), conv_weight.shape()
            )));
        }
        Ok(Self {
            table,
            hasher,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
            streams,
            hidden,
            embedding_dim,
            ngram_size: config.ngram_size,
            conv_kernel: config.ple_conv_kernel_size,
            eps: config.rms_norm_eps,
        })
    }

    pub(super) fn new_request_state(&self, batch_size: usize) -> Qwen4PleState {
        Qwen4PleState::new(&self.hasher, batch_size)
    }

    pub(super) fn rollback_speculative(
        &self,
        state: &mut Qwen4PleState,
        accepted: usize,
        device: Device,
    ) -> Result<()> {
        state.rollback_speculative(
            &self.hasher,
            accepted,
            (self.conv_kernel - 1) * self.ngram_size,
            self.streams * self.hidden,
            device,
        )
    }

    /// Apply uncached full-sequence PLE. The zero-initialized short-convolution
    /// prefix matches a fresh request.
    pub(super) fn forward_uncached(
        &self,
        hyper: &Array,
        token_ids: &[Vec<u32>],
        device: Device,
    ) -> Result<Array> {
        self.forward_uncached_with_probes(hyper, token_ids, device, None)
    }

    pub(super) fn forward_uncached_with_probes(
        &self,
        hyper: &Array,
        token_ids: &[Vec<u32>],
        device: Device,
        probes: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        validate_ple_inputs(hyper, token_ids, self.streams, self.hidden)?;
        let rows = self.hasher.row_ids(token_ids)?;
        self.forward_rows_with_probes(hyper, &rows, None, device, probes)
            .map(|(output, _, _)| output)
    }

    /// Apply PLE to a chunk while preserving its token-hash history and dilated
    /// convolution tail. State is committed only after all MLX operations
    /// succeed, so an error leaves the request cache reusable.
    pub(super) fn forward_cached(
        &self,
        hyper: &Array,
        token_ids: &[Vec<u32>],
        state: &mut Qwen4PleState,
        device: Device,
    ) -> Result<Array> {
        validate_ple_inputs(hyper, token_ids, self.streams, self.hidden)?;
        if state.history.len() != token_ids.len()
            || state
                .history
                .iter()
                .any(|row| row.len() + 1 != self.ngram_size)
        {
            return Err(Error::Model(
                "Qwen4 PLE request state has incompatible rolling history".into(),
            ));
        }
        let mut next_history = state.history.clone();
        let rows = self
            .hasher
            .row_ids_with_history(token_ids, &mut next_history)?;
        if let Some(conv_state) = &state.conv_state {
            let expected = [
                hyper.shape()[0],
                ((self.conv_kernel - 1) * self.ngram_size) as i32,
                (self.streams * self.hidden) as i32,
            ];
            if conv_state.shape() != expected {
                return Err(Error::Model(format!(
                    "Qwen4 PLE convolution state shape mismatch: expected {expected:?}, got {:?}",
                    conv_state.shape()
                )));
            }
        }
        let (output, next_conv_state, conv_input) =
            self.forward_rows(hyper, &rows, state.conv_state.as_ref(), device)?;
        if let Some(tape) = &mut state.speculative {
            tape.segments.push(PleTapeSegment {
                token_ids: token_ids.to_vec(),
                conv_input,
                len: usize::try_from(hyper.shape()[1])
                    .map_err(|_| Error::Model("Qwen4 PLE sequence length is invalid".into()))?,
            });
        }
        state.history = next_history;
        state.conv_state = Some(next_conv_state);
        Ok(output)
    }

    fn forward_rows(
        &self,
        hyper: &Array,
        rows: &[Vec<Vec<u64>>],
        previous_conv_state: Option<&Array>,
        device: Device,
    ) -> Result<(Array, Array, Array)> {
        self.forward_rows_with_probes(hyper, rows, previous_conv_state, device, None)
    }

    fn forward_rows_with_probes(
        &self,
        hyper: &Array,
        rows: &[Vec<Vec<u64>>],
        previous_conv_state: Option<&Array>,
        device: Device,
        mut probes: Option<&mut Vec<Array>>,
    ) -> Result<(Array, Array, Array)> {
        let shape = hyper.shape();
        let (batch, sequence) = (shape[0], shape[1]);
        let embeddings = self.table.lookup_token_rows(rows, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(embeddings.try_clone()?);
        }
        if embeddings.shape() != [batch, sequence, self.embedding_dim as i32] {
            return Err(Error::Model(format!(
                "Qwen4 PLE embedding lookup expected [{batch},{sequence},{}], got {:?}",
                self.embedding_dim,
                embeddings.shape()
            )));
        }
        let key = self.key_proj.forward(&embeddings, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(key.try_clone()?);
        }
        let key = zero_centered_group_norm(
            &key,
            &self.norm_key,
            self.streams,
            self.hidden,
            self.eps,
            device,
        )?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(key.try_clone()?);
        }
        let query = zero_centered_group_norm(
            hyper,
            &self.norm_query,
            self.streams,
            self.hidden,
            self.eps,
            device,
        )?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(query.try_clone()?);
        }
        let key = key.reshape(
            &[batch, sequence, self.streams as i32, self.hidden as i32],
            device,
        )?;
        let query = query.reshape(
            &[batch, sequence, self.streams as i32, self.hidden as i32],
            device,
        )?;
        // MLX's BF16 reduction and Python-scalar division preserve the
        // activation dtype here. sum_axis_keepdims accumulates/returns F32 in
        // rMLX, so round the dot product back before applying the BF16 scale.
        let dot = sum_axis_keepdims(&multiply(&key, &query, device)?, -1, device)?
            .astype(key.dtype(), device)?;
        let score_scale =
            rmlx_mlx::scalar_f32((self.hidden as f32).sqrt()).astype(key.dtype(), device)?;
        let score = divide(&dot, &score_scale, device)?;
        let signed_magnitude = signed_sqrt_abs(&score, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(score.try_clone()?);
            captures.push(signed_magnitude.try_clone()?);
        }
        let values = self.value_proj.forward(&embeddings, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(values.try_clone()?);
        }
        let values = values.reshape(&[batch, sequence, 1, self.hidden as i32], device)?;
        let gated = multiply(&sigmoid(&signed_magnitude, device)?, &values, device)?.reshape(
            &[batch, sequence, (self.streams * self.hidden) as i32],
            device,
        )?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(gated.try_clone()?);
        }
        let normed = zero_centered_group_norm(
            &gated,
            &self.norm_conv,
            self.streams,
            self.hidden,
            self.eps,
            device,
        )?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(normed.try_clone()?);
        }
        let context = (self.conv_kernel - 1)
            .checked_mul(self.ngram_size)
            .ok_or_else(|| Error::Model("Qwen4 PLE convolution context overflow".into()))?;
        let prefix = match previous_conv_state {
            Some(previous) => previous.try_clone()?,
            None => zeros(
                &[batch, context as i32, (self.streams * self.hidden) as i32],
                normed.dtype(),
                device,
            )?,
        };
        let conv_input = concatenate(&[&prefix, &normed], 1, device)?;
        let conv = conv1d(
            &conv_input,
            &self.conv_weight,
            1,
            0,
            self.ngram_size as i32,
            (self.streams * self.hidden) as i32,
            device,
        )?;
        let conv_activated = silu(&conv, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(conv.try_clone()?);
            captures.push(conv_activated.try_clone()?);
        }
        let output = add(&gated, &conv_activated, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(output.try_clone()?);
        }
        let next_state = if context == 0 {
            zeros(
                &[batch, 0, (self.streams * self.hidden) as i32],
                normed.dtype(),
                device,
            )?
        } else {
            let total = context as i32 + sequence;
            conv_input.slice(
                &[0, total - context as i32, 0],
                &[batch, total, (self.streams * self.hidden) as i32],
                &[1, 1, 1],
                device,
            )?
        };
        Ok((output, next_state, conv_input))
    }
}

/// Match the reference's signed square-root gate: `sqrt(max(abs(score), 1e-6)) * sign(score)`.
fn signed_sqrt_abs(score: &Array, device: Device) -> Result<Array> {
    let negative = rmlx_mlx::negative(score, device)?;
    let epsilon = rmlx_mlx::scalar_f32(1e-6).astype(score.dtype(), device)?;
    let zero = rmlx_mlx::scalar_f32(0.0).astype(score.dtype(), device)?;
    let magnitude = sqrt(
        &maximum(&maximum(score, &negative, device)?, &epsilon, device)?,
        device,
    )?;
    where_cond(
        &greater_equal(score, &zero, device)?,
        &magnitude,
        &rmlx_mlx::negative(&magnitude, device)?,
        device,
    )
}

/// Request-local PLE state. Keep one instance per PLE layer and agent.
#[allow(missing_debug_implementations)]
struct PleTapeSegment {
    token_ids: Vec<Vec<u32>>,
    /// Prefix conv tail followed by this chunk's normalized PLE rows.
    conv_input: Array,
    len: usize,
}

#[allow(missing_debug_implementations)]
struct PleSpeculativeTape {
    initial_history: Vec<Vec<u32>>,
    initial_conv_state: Option<Array>,
    segments: Vec<PleTapeSegment>,
}

#[allow(missing_debug_implementations)]
pub(super) struct Qwen4PleState {
    history: Vec<Vec<u32>>,
    conv_state: Option<Array>,
    speculative: Option<PleSpeculativeTape>,
}

impl Qwen4PleState {
    pub(super) fn new(hasher: &PleHasher, batch_size: usize) -> Self {
        Self {
            history: hasher.initial_history(batch_size),
            conv_state: None,
            speculative: None,
        }
    }

    pub(super) fn arm_speculative(&mut self) -> Result<()> {
        if self.speculative.is_some() {
            return Err(Error::Model(
                "Qwen4 PLE speculative tape already armed".into(),
            ));
        }
        self.speculative = Some(PleSpeculativeTape {
            initial_history: self.history.clone(),
            initial_conv_state: self.conv_state.as_ref().map(Array::try_clone).transpose()?,
            segments: Vec::new(),
        });
        Ok(())
    }

    pub(super) fn commit_speculative(&mut self) {
        self.speculative = None;
    }

    /// Restore the PLE state after the first `accepted` positions of this
    /// speculative round, including an interior position of a multi-token
    /// forward chunk.
    pub(super) fn rollback_speculative(
        &mut self,
        hasher: &PleHasher,
        accepted: usize,
        context: usize,
        width: usize,
        device: Device,
    ) -> Result<()> {
        let tape = self.speculative.take().ok_or_else(|| {
            Error::Model("Qwen4 PLE speculative rollback has no active tape".into())
        })?;
        let round_len = tape
            .segments
            .iter()
            .map(|segment| segment.len)
            .sum::<usize>();
        if accepted > round_len {
            self.speculative = Some(tape);
            return Err(Error::Model(format!(
                "Qwen4 PLE rollback keeps {accepted} of {round_len} speculative tokens"
            )));
        }
        if accepted == 0 {
            self.history = tape.initial_history;
            self.conv_state = tape.initial_conv_state;
            return Ok(());
        }
        let mut accepted_ids = vec![Vec::with_capacity(accepted); self.history.len()];
        let mut remaining = accepted;
        let mut conv_parts = Vec::with_capacity(tape.segments.len());
        for (idx, segment) in tape.segments.iter().enumerate() {
            let keep = remaining.min(segment.len);
            for (row, tokens) in accepted_ids.iter_mut().zip(&segment.token_ids) {
                row.extend(tokens.iter().take(keep).copied());
            }
            remaining -= keep;
            let seq_len = segment.conv_input.shape()[1];
            if idx == 0 {
                conv_parts.push(segment.conv_input.try_clone()?);
            } else {
                if seq_len < context as i32 {
                    return Err(Error::Model(
                        "Qwen4 PLE taped conv prefix is shorter than context".into(),
                    ));
                }
                conv_parts.push(segment.conv_input.slice(
                    &[0, context as i32, 0],
                    &[
                        segment.conv_input.shape()[0],
                        seq_len,
                        segment.conv_input.shape()[2],
                    ],
                    &[1, 1, 1],
                    device,
                )?);
            }
            if remaining == 0 {
                break;
            }
        }
        if remaining != 0 {
            return Err(Error::Model(
                "Qwen4 PLE tape did not contain the accepted prefix".into(),
            ));
        }
        let mut history = tape.initial_history;
        hasher.row_ids_with_history(&accepted_ids, &mut history)?;
        let stitched = if conv_parts.len() == 1 {
            conv_parts
                .pop()
                .ok_or_else(|| Error::Model("Qwen4 PLE rollback lost its conv tape".into()))?
        } else {
            let refs = conv_parts.iter().collect::<Vec<_>>();
            concatenate(&refs, 1, device)?
        };
        let batch = stitched.shape()[0];
        let state = if context == 0 {
            zeros(&[batch, 0, width as i32], stitched.dtype(), device)?
        } else {
            stitched.slice(
                &[0, accepted as i32, 0],
                &[batch, accepted as i32 + context as i32, width as i32],
                &[1, 1, 1],
                device,
            )?
        };
        self.history = history;
        self.conv_state = Some(state);
        Ok(())
    }

    pub(super) fn eval_state(&self) -> Result<()> {
        if let Some(conv) = &self.conv_state {
            conv.eval()?;
        }
        Ok(())
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        let current = self.conv_state.as_ref().map_or(0, ple_array_bytes);
        current.saturating_add(self.speculative.as_ref().map_or(0, |tape| {
            tape.initial_conv_state
                .as_ref()
                .map_or(0, ple_array_bytes)
                .saturating_add(
                    tape.segments
                        .iter()
                        .map(|segment| {
                            ple_array_bytes(&segment.conv_input).saturating_add(
                                segment
                                    .token_ids
                                    .iter()
                                    .map(|row| (row.len() as u64).saturating_mul(4))
                                    .sum::<u64>(),
                            )
                        })
                        .sum::<u64>(),
                )
                .saturating_add(
                    tape.initial_history
                        .iter()
                        .map(|row| (row.len() as u64).saturating_mul(4))
                        .sum::<u64>(),
                )
        }))
    }
}

fn ple_array_bytes(array: &Array) -> u64 {
    let item = match array.dtype() {
        Dtype::F32 | Dtype::I32 | Dtype::U32 => 4_u64,
        Dtype::Bf16 | Dtype::F16 => 2,
        Dtype::U8 => 1,
    };
    array
        .shape()
        .into_iter()
        .try_fold(item, |bytes, dim| {
            u64::try_from(dim)
                .ok()
                .and_then(|dim| bytes.checked_mul(dim))
        })
        .unwrap_or(u64::MAX)
}

fn validate_ple_inputs(
    hyper: &Array,
    token_ids: &[Vec<u32>],
    streams: usize,
    hidden: usize,
) -> Result<()> {
    let shape = hyper.shape();
    if shape.len() != 3
        || shape[0] <= 0
        || shape[1] <= 0
        || token_ids.len() != usize::try_from(shape[0]).unwrap_or(0)
        || token_ids
            .iter()
            .any(|row| row.len() != usize::try_from(shape[1]).unwrap_or(0))
        || shape[2] != (streams * hidden) as i32
    {
        return Err(Error::Model(format!(
            "Qwen4 PLE expected hyper [batch,sequence,{}] and aligned token IDs, got {:?}",
            streams * hidden,
            shape
        )));
    }
    Ok(())
}

fn zero_centered_group_norm(
    x: &Array,
    weight: &Array,
    streams: usize,
    hidden: usize,
    eps: f32,
    device: Device,
) -> Result<Array> {
    let shape = x.shape();
    if shape.len() != 3 || shape[2] != (streams * hidden) as i32 || weight.shape() != [shape[2]] {
        return Err(Error::Model(
            "Qwen4 PLE grouped RMSNorm shape mismatch".into(),
        ));
    }
    let grouped = x.reshape(&[shape[0], shape[1], streams as i32, hidden as i32], device)?;
    let grouped_f32 = grouped.astype(Dtype::F32, device)?;
    // Match mlx_vlm's Qwen4ExpRMSNorm exactly: promote activations and centered
    // gamma to F32, normalize and scale in F32, then cast once to input dtype.
    // mlx_fast_rms_norm returns BF16 for BF16 inputs, which rounds the
    // normalized value too early and creates noticeable PLE score drift.
    let square = multiply(&grouped_f32, &grouped_f32, device)?;
    let mean_square = divide(
        &sum_axis_keepdims(&square, -1, device)?,
        &rmlx_mlx::scalar_f32(hidden as f32),
        device,
    )?;
    let inv_denominator = rsqrt(
        &add(&mean_square, &rmlx_mlx::scalar_f32(eps), device)?,
        device,
    )?;
    let normalized = multiply(&grouped_f32, &inv_denominator, device)?;
    let scale = add(
        &weight.astype(Dtype::F32, device)?,
        &rmlx_mlx::scalar_f32(1.0),
        device,
    )?
    .reshape(&[1, 1, streams as i32, hidden as i32], device)?;
    multiply(&normalized, &scale, device)?
        .astype(x.dtype(), device)?
        .reshape(&shape, device)
}

#[cfg(test)]
mod tests {
    use super::Qwen4PleLayer;
    use crate::{
        layers::Linear,
        qwen4_exp::{config::Qwen4ExpConfig, ple::PleHasher, ple_storage::PleMmapTable},
    };
    use rmlx_mlx::{concatenate, Array, Device};
    use safetensors::tensor::TensorView;
    use std::collections::BTreeMap;

    fn tiny_config() -> Qwen4ExpConfig {
        let json = r#"{
          "architectures":["Qwen4MoeForConditionalGeneration"],
          "text_config":{
            "num_hidden_layers":1,"hidden_size":16,"num_attention_heads":1,
            "num_key_value_heads":1,"head_dim":16,"vocab_size":8,
            "num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":8,
            "shared_expert_intermediate_size":4,"hc_count":2,"hc_lowrank":2,
            "linear_num_value_heads":2,"linear_num_key_heads":1,
            "linear_key_head_dim":4,"linear_value_head_dim":4,
            "linear_conv_kernel_dim":2,"indexer_n_heads":1,"indexer_kv_heads":1,
            "indexer_head_dim":4,"indexer_budget":2,"indexer_compress_ratio":1,
            "ngram_size":2,"heads_per_ngram":1,"ngram_vocab_size_base":1,
            "ple_embed_dim":64,"ple_layer_ids":[1],"ple_conv_kernel_size":3,
            "layer_types":["linear_attention"],"rope_parameters":{
              "rope_theta":10000,"partial_rotary_factor":0.5
            },"eos_token_id":2
          }
        }"#;
        let cfg: rmlx_loader::ModelConfig = serde_json::from_str(json).expect("tiny model config");
        let value: serde_json::Value = serde_json::from_str(json).expect("tiny config JSON");
        Qwen4ExpConfig::from_model_config(&cfg, None, value.get("text_config"))
            .expect("parse tiny Qwen4 config")
    }

    fn fixture_table(root: &std::path::Path) {
        let prefix = "model.layers.0.ple.ple_embedding.ngram_embedding.shards.0";
        let weights = vec![0_u8; 2 * 8 * 4];
        let scales = [0x80_u8, 0x3f, 0x80, 0x3f];
        let biases = [0x00_u8, 0x3f, 0x80, 0x3f]; // BF16 [0.5, 1.0].
        let tensors = [
            (
                format!("{prefix}.weight"),
                TensorView::new(safetensors::Dtype::U32, vec![2, 8], &weights).expect("weight"),
            ),
            (
                format!("{prefix}.scales"),
                TensorView::new(safetensors::Dtype::BF16, vec![2, 1], &scales).expect("scales"),
            ),
            (
                format!("{prefix}.biases"),
                TensorView::new(safetensors::Dtype::BF16, vec![2, 1], &biases).expect("biases"),
            ),
        ];
        let bytes = safetensors::serialize(tensors, None).expect("serialize table");
        std::fs::write(root.join("weights.safetensors"), bytes).expect("write table");
        let mut weight_map = BTreeMap::new();
        for component in ["weight", "scales", "biases"] {
            weight_map.insert(format!("{prefix}.{component}"), "weights.safetensors");
        }
        let index = serde_json::json!({"weight_map": weight_map});
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).expect("serialize index"),
        )
        .expect("write index");
    }

    fn assert_close(a: &Array, b: &Array) -> rmlx_core::error::Result<()> {
        let a = a.astype(rmlx_mlx::Dtype::F32, Device::Gpu)?;
        let b = b.astype(rmlx_mlx::Dtype::F32, Device::Gpu)?;
        Array::eval(&a)?;
        Array::eval(&b)?;
        let a = a.to_bytes()?;
        let b = b.to_bytes()?;
        assert_eq!(a.len(), b.len());
        let max_diff = a
            .chunks_exact(4)
            .zip(b.chunks_exact(4))
            .map(|(x, y)| {
                let x = f32::from_le_bytes(x.try_into().expect("f32 bytes"));
                let y = f32::from_le_bytes(y.try_into().expect("f32 bytes"));
                (x - y).abs()
            })
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-5, "cached PLE max diff {max_diff}");
        Ok(())
    }

    #[test]
    fn uncached_ple_layer_preserves_shape_for_zero_projection_fixture(
    ) -> rmlx_core::error::Result<()> {
        let root = tempfile::tempdir().expect("temp model dir");
        fixture_table(root.path());
        let config = tiny_config();
        let table = PleMmapTable::open(root.path(), "model.layers.0", 2, Some(2), Some(64))?;
        let hasher = PleHasher::new(&config, 0)?;
        let layer = Qwen4PleLayer::new(
            table,
            hasher,
            Linear::Plain {
                weight: Array::from_f32_slice(&vec![0.0; 32 * 64], &[32, 64])?,
            },
            Linear::Plain {
                weight: Array::from_f32_slice(&vec![0.0; 16 * 64], &[16, 64])?,
            },
            Array::from_f32_slice(&[0.0; 32], &[32])?,
            Array::from_f32_slice(&[0.0; 32], &[32])?,
            Array::from_f32_slice(&[0.0; 32], &[32])?,
            Array::from_f32_slice(&[0.0; 96], &[32, 3, 1])?,
            &config,
        )?;
        let hyper = Array::from_f32_slice(&[0.0; 64], &[1, 2, 32])?;
        let output = layer.forward_uncached(&hyper, &[vec![3, 4]], Device::Cpu)?;
        assert_eq!(output.shape(), [1, 2, 32]);
        Array::eval(&output)?;
        assert!(output.to_bytes()?.iter().all(|byte| *byte == 0));
        Ok(())
    }

    #[test]
    fn cached_ple_chunks_match_full_sequence_across_eos_and_dilated_conv(
    ) -> rmlx_core::error::Result<()> {
        let root = tempfile::tempdir().expect("temp model dir");
        fixture_table(root.path());
        let config = tiny_config();
        let table = PleMmapTable::open(root.path(), "model.layers.0", 16, Some(2), Some(64))?;
        let hasher = PleHasher::new(&config, 0)?;

        let mut key = vec![0.0_f32; 32 * 64];
        for row in 0..32 {
            key[row * 64 + row] = 0.125;
        }
        let mut value = vec![0.0_f32; 16 * 64];
        for row in 0..16 {
            value[row * 64 + row] = 0.25;
        }
        let mut conv = vec![0.0_f32; 32 * 3];
        for channel in 0..32 {
            conv[channel * 3] = 0.125;
            conv[channel * 3 + 1] = 0.25;
            conv[channel * 3 + 2] = 0.5;
        }
        let layer = Qwen4PleLayer::new(
            table,
            hasher,
            Linear::Plain {
                weight: Array::from_f32_slice(&key, &[32, 64])?,
            },
            Linear::Plain {
                weight: Array::from_f32_slice(&value, &[16, 64])?,
            },
            Array::from_f32_slice(&[0.0; 32], &[32])?,
            Array::from_f32_slice(&[0.0; 32], &[32])?,
            Array::from_f32_slice(&[0.0; 32], &[32])?,
            Array::from_f32_slice(&conv, &[32, 3, 1])?,
            &config,
        )?;
        let mut hyper_values = vec![0.0_f32; 4 * 32];
        for (index, value) in hyper_values.iter_mut().enumerate() {
            *value = ((index * 17 % 29) as f32 - 14.0) / 13.0;
        }
        let hyper_a = Array::from_f32_slice(&hyper_values, &[1, 4, 32])?;
        let hyper_b_values = hyper_values.iter().rev().copied().collect::<Vec<_>>();
        let hyper_b = Array::from_f32_slice(&hyper_b_values, &[1, 4, 32])?;
        let tokens_a = vec![vec![3, 4, 2, 5]];
        let tokens_b = vec![vec![6, 2, 3, 4]];
        let full_a = layer.forward_uncached(&hyper_a, &tokens_a, Device::Gpu)?;
        let full_b = layer.forward_uncached(&hyper_b, &tokens_b, Device::Gpu)?;
        let first_a_hyper = hyper_a.slice(&[0, 0, 0], &[1, 2, 32], &[1, 1, 1], Device::Gpu)?;
        let second_a_hyper = hyper_a.slice(&[0, 2, 0], &[1, 4, 32], &[1, 1, 1], Device::Gpu)?;
        let first_b_hyper = hyper_b.slice(&[0, 0, 0], &[1, 2, 32], &[1, 1, 1], Device::Gpu)?;
        let second_b_hyper = hyper_b.slice(&[0, 2, 0], &[1, 4, 32], &[1, 1, 1], Device::Gpu)?;
        let mut state_a = layer.new_request_state(1);
        let mut state_b = layer.new_request_state(1);
        let first_a =
            layer.forward_cached(&first_a_hyper, &[vec![3, 4]], &mut state_a, Device::Gpu)?;
        let first_b =
            layer.forward_cached(&first_b_hyper, &[vec![6, 2]], &mut state_b, Device::Gpu)?;
        assert_eq!(
            state_a
                .conv_state
                .as_ref()
                .expect("agent A conv tail")
                .shape(),
            [1, 4, 32]
        );
        assert_eq!(
            state_b
                .conv_state
                .as_ref()
                .expect("agent B conv tail")
                .shape(),
            [1, 4, 32]
        );
        let second_a =
            layer.forward_cached(&second_a_hyper, &[vec![2, 5]], &mut state_a, Device::Gpu)?;
        let second_b =
            layer.forward_cached(&second_b_hyper, &[vec![3, 4]], &mut state_b, Device::Gpu)?;
        let chunked_a = concatenate(&[&first_a, &second_a], 1, Device::Gpu)?;
        let chunked_b = concatenate(&[&first_b, &second_b], 1, Device::Gpu)?;
        assert_close(&full_a, &chunked_a)?;
        assert_close(&full_b, &chunked_b)?;
        Ok(())
    }
}

#[cfg(test)]
mod gate_formula_tests {
    use super::signed_sqrt_abs;
    use rmlx_core::error::Result;
    use rmlx_mlx::{Array, Device};

    #[test]
    fn zero_centered_group_norm_matches_f32_reference_before_bf16_rounding() -> Result<()> {
        use super::zero_centered_group_norm;
        use rmlx_mlx::{Array, Dtype};

        let device = Device::Cpu;
        let x = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4])?
            .astype(Dtype::Bf16, device)?;
        let gamma = Array::from_f32_slice(&[0.125, -0.125, 0.25, -0.25], &[4])?
            .astype(Dtype::Bf16, device)?;
        let actual = zero_centered_group_norm(&x, &gamma, 2, 2, 1e-6, device)?;
        actual.eval()?;

        let rms_a = (2.5_f32 + 1e-6).sqrt();
        let rms_b = (12.5_f32 + 1e-6).sqrt();
        let expected_f32 = [
            (1.0 / rms_a) * 1.125,
            (2.0 / rms_a) * 0.875,
            (3.0 / rms_b) * 1.25,
            (4.0 / rms_b) * 0.75,
        ];
        let expected =
            Array::from_f32_slice(&expected_f32, &[1, 1, 4])?.astype(Dtype::Bf16, device)?;
        expected.eval()?;
        assert_eq!(actual.to_bytes()?, expected.to_bytes()?);
        Ok(())
    }

    #[test]
    fn signed_sqrt_gate_matches_qwen4_reference_formula() -> Result<()> {
        use rmlx_mlx::Dtype;

        let score = Array::from_f32_slice(&[4.0, -0.25, 0.0], &[1, 1, 3])?;
        let actual = signed_sqrt_abs(&score, Device::Cpu)?;
        actual.eval()?;
        let bytes = actual.to_bytes()?;
        let values = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("f32 bytes")))
            .collect::<Vec<_>>();
        assert!((values[0] - 2.0).abs() < 1e-6, "{values:?}");
        assert!((values[1] + 0.5).abs() < 1e-6, "{values:?}");
        assert!((values[2] - 1e-3).abs() < 1e-6, "{values:?}");

        let bf16 = score.astype(Dtype::Bf16, Device::Cpu)?;
        let bf16_gate = signed_sqrt_abs(&bf16, Device::Cpu)?;
        assert_eq!(bf16_gate.dtype(), Dtype::Bf16);
        Ok(())
    }
}
