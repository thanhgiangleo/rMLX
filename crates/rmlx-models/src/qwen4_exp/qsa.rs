//! Qwen4 QSA selector math used by the text decoder.
//!
//! This builds the exact dense boolean mask consumed by rMLX SDPA. A future
//! fused sparse kernel may consume `selected_blocks` directly, but must retain
//! this selector's block/tail/casual semantics.

#![allow(
    clippy::indexing_slicing,
    reason = "fixed-rank shapes are validated before accessing their dimensions"
)]

use rmlx_core::error::{Error, Result};
use rmlx_mlx::{
    add, arange, argpartition, concatenate, divide, expand_dims, floor_divide, greater_equal,
    matmul, maximum, multiply, rope, rope_with_freqs, scalar_f32, sum_axis, zeros, Array, Device,
    Dtype,
};

use crate::{
    layers::Linear,
    qwen3_5_moe::attention::{f32_rms_norm, FullAttention},
    qwen4_exp::qwen4_text_rope,
    qwen4_exp::{config::Qwen4ExpConfig, qsa_cache::QsaIndexerCache},
};

/// Text-only QSA indexer projection, key compressor, and selector.
///
/// The checkpoint's text path uses one indexer KV head. The returned raw key
/// rows must be staged in `QsaIndexerCache` and committed only after target KV
/// attention succeeds; callers can pass the cache's existing raw keys as
/// `history_keys` on subsequent chunks.
#[allow(missing_debug_implementations)]
pub(super) struct QsaIndexer {
    index_qk_proj: Linear,
    q_norm_weight: Array,
    k_norm_weight: Array,
    q_heads: usize,
    head_dim: usize,
    rope_dims: usize,
    rope_theta: f32,
    rms_norm_eps: f32,
    compress_ratio: usize,
    block_topk: usize,
    compressed_key_freqs: Array,
}

impl QsaIndexer {
    /// Build the indexer from checkpoint-loaded tensors and the parsed text
    /// configuration. Qwen4's `block_topk` is token budget divided by the
    /// compression ratio.
    pub(super) fn from_parts(
        index_qk_proj: Linear,
        q_norm_weight: Array,
        k_norm_weight: Array,
        config: &Qwen4ExpConfig,
    ) -> Result<Self> {
        if config.indexer_kv_heads != 1
            || q_norm_weight.shape() != [config.indexer_head_dim as i32]
            || k_norm_weight.shape() != [config.indexer_head_dim as i32]
        {
            return Err(Error::Config(format!(
                "Qwen4 QSA indexer requires one KV head and norm vectors of width {}; got kv_heads={}, q_norm={:?}, k_norm={:?}",
                config.indexer_head_dim,
                config.indexer_kv_heads,
                q_norm_weight.shape(),
                k_norm_weight.shape()
            )));
        }
        let freq_count = config.indexer_head_dim / 2;
        if config.rope_dims == 0
            || config.rope_dims > config.indexer_head_dim
            || !config.rope_dims.is_multiple_of(2)
            || !config.indexer_head_dim.is_multiple_of(2)
            || config.indexer_compress_ratio == 0
        {
            return Err(Error::Config(
                "Qwen4 QSA indexer has invalid rotary/compression geometry".into(),
            ));
        }
        let mut frequencies = vec![f32::INFINITY; freq_count];
        for (i, frequency) in frequencies
            .iter_mut()
            .take(config.rope_dims / 2)
            .enumerate()
        {
            *frequency = config.indexer_compress_ratio as f32
                / config
                    .rope_theta
                    .powf((2 * i) as f32 / config.rope_dims as f32);
        }
        let compressed_key_freqs = Array::from_f32_slice(
            &frequencies,
            &[i32::try_from(freq_count)
                .map_err(|_| Error::Config("QSA rotary width exceeds i32".into()))?],
        )?;
        // Reference `Qwen4ExpRMSNorm` keeps gamma = 1 + w in F32.
        let gamma = |w: &Array| -> Result<Array> {
            add(
                &w.astype(Dtype::F32, Device::Cpu)?,
                &scalar_f32(1.0),
                Device::Cpu,
            )
        };
        let q_norm_weight = gamma(&q_norm_weight)?;
        let k_norm_weight = gamma(&k_norm_weight)?;
        Ok(Self {
            index_qk_proj,
            q_norm_weight,
            k_norm_weight,
            q_heads: config.indexer_n_heads,
            head_dim: config.indexer_head_dim,
            rope_dims: config.rope_dims,
            rope_theta: config.rope_theta,
            rms_norm_eps: config.rms_norm_eps,
            compress_ratio: config.indexer_compress_ratio,
            block_topk: config.indexer_budget / config.indexer_compress_ratio,
            compressed_key_freqs,
        })
    }

    /// Project this dense text chunk, append its raw index keys to the supplied
    /// raw-key prefix, and return `(qsa_mask, new_raw_keys)`. `offset` is the
    /// absolute sequence offset shared by all batch rows; ragged/left-padded
    /// chunks are handled by the mask primitive but are not yet accepted by
    /// this text indexer entry point.
    #[cfg(test)]
    pub(super) fn select_text_chunk(
        &self,
        hidden: &Array,
        history_keys: Option<&Array>,
        offset: i32,
        device: Device,
    ) -> Result<(Array, Array)> {
        let selection = self.select_text_scores(hidden, history_keys, offset, device)?;
        let mask = selection.dense_mask(self, device)?;
        Ok((mask, selection.raw_keys))
    }

    /// Score the compressed blocks for this chunk without committing to a mask
    /// or a block list, so the caller can pick the dense-mask path or the
    /// indexed sparse kernel the way the reference does.
    pub(super) fn select_text_scores(
        &self,
        hidden: &Array,
        history_keys: Option<&Array>,
        offset: i32,
        device: Device,
    ) -> Result<QsaSelection> {
        let shape = hidden.shape();
        if hidden.ndim() != 3
            || shape[0] <= 0
            || shape[1] <= 0
            || shape[2] <= 0
            || offset < 0
            || history_keys.is_some_and(|keys| {
                keys.ndim() != 3
                    || keys.shape()[0] != shape[0]
                    || keys.shape()[2] != self.head_dim as i32
                    || keys.shape()[1] != offset
            })
        {
            return Err(Error::Model(format!(
                "Qwen4 QSA expects dense [batch,seq,hidden] and an aligned raw-key prefix; hidden={shape:?}, offset={offset}, prefix={:?}",
                history_keys.map(Array::shape)
            )));
        }
        let (batch, seq) = (shape[0], shape[1]);
        let projection_width = (self.q_heads + 1) * self.head_dim;
        let projected = self.index_qk_proj.forward(hidden, device)?;
        if projected.shape() != [batch, seq, projection_width as i32] {
            return Err(Error::Model(format!(
                "Qwen4 QSA projection expected width {projection_width}, got {:?}",
                projected.shape()
            )));
        }
        let projected = projected.reshape(
            &[batch, seq, (self.q_heads + 1) as i32, self.head_dim as i32],
            device,
        )?;
        let queries = projected.slice(
            &[0, 0, 0, 0],
            &[batch, seq, self.q_heads as i32, self.head_dim as i32],
            &[1, 1, 1, 1],
            device,
        )?;
        let raw_keys = projected
            .slice(
                &[0, 0, self.q_heads as i32, 0],
                &[batch, seq, (self.q_heads + 1) as i32, self.head_dim as i32],
                &[1, 1, 1, 1],
                device,
            )?
            .reshape(&[batch, seq, self.head_dim as i32], device)?;
        let full_keys = match history_keys {
            Some(history) => concatenate(&[history, &raw_keys], 1, device)?,
            None => raw_keys.try_clone()?,
        };
        let key_len = usize::try_from(full_keys.shape()[1])
            .map_err(|_| Error::Model("Qwen4 QSA key length is negative".into()))?;

        // Text-only Qwen4 has equal MRoPE coordinates across axes, so standard
        // partial RoPE is equivalent. Multimodal position IDs remain refused by
        // this API and require the full MRoPE position selector.
        let q_norm = qwen4_indexer_norm(&queries, &self.q_norm_weight, self.rms_norm_eps, device)?;
        let q_norm = q_norm.transpose(&[0, 2, 1, 3], device)?;
        let kernel_ok = device == Device::Gpu && matches!(q_norm.dtype(), Dtype::Bf16 | Dtype::F16);
        let queries = if kernel_ok {
            qwen4_text_rope(
                &q_norm,
                self.rope_dims as i32,
                self.rope_theta,
                offset,
                1,
                device,
            )?
        } else {
            rope(
                &q_norm,
                self.rope_dims as i32,
                false,
                self.rope_theta,
                1.0,
                offset,
                device,
            )?
        };

        let block_count = key_len / self.compress_ratio;
        let scores = if block_count == 0 {
            zeros(&[batch, seq, 0], Dtype::F32, device)?
        } else {
            let complete_len = i32::try_from(block_count * self.compress_ratio)
                .map_err(|_| Error::Model("Qwen4 QSA complete prefix exceeds i32".into()))?;
            let complete_keys = full_keys.slice(
                &[0, 0, 0],
                &[batch, complete_len, self.head_dim as i32],
                &[1, 1, 1],
                device,
            )?;
            let pooled = complete_keys.astype(Dtype::F32, device)?.reshape(
                &[
                    batch,
                    block_count as i32,
                    self.compress_ratio as i32,
                    self.head_dim as i32,
                ],
                device,
            )?;
            let pooled = divide(
                &sum_axis(&pooled, 2, device)?,
                &scalar_f32(self.compress_ratio as f32),
                device,
            )?
            .astype(full_keys.dtype(), device)?;
            let pooled =
                qwen4_indexer_norm(&pooled, &self.k_norm_weight, self.rms_norm_eps, device)?
                    .reshape(
                        &[batch, 1, block_count as i32, self.head_dim as i32],
                        device,
                    )?;
            let pooled = if kernel_ok && pooled.dtype() == q_norm.dtype() {
                qwen4_text_rope(
                    &pooled,
                    self.rope_dims as i32,
                    self.rope_theta,
                    0,
                    self.compress_ratio as i32,
                    device,
                )?
            } else {
                rope_with_freqs(
                    &pooled,
                    self.head_dim as i32,
                    false,
                    1.0,
                    0,
                    &self.compressed_key_freqs,
                    device,
                )?
            };
            score_blocks(&queries, &pooled, self.head_dim, device)?
        };
        let mut query_end_values = Vec::with_capacity((batch * seq) as usize);
        for _ in 0..batch {
            for token in 0..seq {
                query_end_values.push(
                    offset
                        .checked_add(token)
                        .and_then(|position| position.checked_add(1))
                        .ok_or_else(|| Error::Model("Qwen4 QSA query offset overflow".into()))?,
                );
            }
        }
        let query_ends = Array::from_i32_slice(&query_end_values, &[batch, seq])?;
        Ok(QsaSelection {
            scores,
            query_ends,
            key_len,
            batch,
            seq,
            raw_keys,
        })
    }
}

/// Block scores and geometry for one QSA chunk, before choosing how to attend.
#[allow(missing_debug_implementations)]
pub(super) struct QsaSelection {
    scores: Array,
    query_ends: Array,
    key_len: usize,
    batch: i32,
    seq: i32,
    pub(super) raw_keys: Array,
}

impl QsaSelection {
    /// Dense boolean `[batch,1,query,key]` mask (decode and non-GPU fallback).
    fn dense_mask(&self, indexer: &QsaIndexer, device: Device) -> Result<Array> {
        let left_padding = Array::from_i32_slice(&vec![0; self.batch as usize], &[self.batch])?;
        build_attention_mask(
            &self.scores,
            &self.query_ends,
            &left_padding,
            self.key_len,
            indexer.compress_ratio,
            indexer.block_topk,
            device,
        )
    }

    /// Selected block ids `[batch,query,block_topk]`, `-1` for unused slots,
    /// matching the reference `select_from_projected` for zero left padding.
    fn selected_blocks(&self, indexer: &QsaIndexer, device: Device) -> Result<Array> {
        let (batch, seq) = (self.batch, self.seq);
        let ratio = indexer.compress_ratio as f32;
        let topk = indexer.block_topk as i32;
        let block_count = self.key_len / indexer.compress_ratio;
        let ends_f = self.query_ends.astype(Dtype::F32, device)?;
        let complete_counts = floor_divide(&ends_f, &scalar_f32(ratio), device)?;
        let complete_3d = expand_dims(&complete_counts, 2, device)?;
        let neg_inf = scalar_f32(f32::NEG_INFINITY);

        let mut scores = if block_count == 0 {
            None
        } else {
            let ids = arange(0.0, block_count as f64, 1.0, device)?
                .reshape(&[1, 1, block_count as i32], device)?;
            let valid = greater_equal(&complete_3d, &add(&ids, &scalar_f32(1.0), device)?, device)?;
            Some(rmlx_mlx::where_cond(
                &valid,
                &self.scores,
                &neg_inf,
                device,
            )?)
        };
        if (block_count as i32) < topk {
            let pad =
                rmlx_mlx::broadcast_to(&neg_inf, &[batch, seq, topk - block_count as i32], device)?;
            scores = Some(match scores {
                Some(existing) => concatenate(&[&existing, &pad], 2, device)?,
                None => pad,
            });
        }
        let scores = scores.ok_or_else(|| Error::Model("Qwen4 QSA has no block scores".into()))?;
        let width = scores.shape()[2];
        let top = argpartition(&scores, -topk, -1, device)?.slice(
            &[0, 0, width - topk],
            &[batch, seq, width],
            &[1, 1, 1],
            device,
        )?;
        let top = top.astype(Dtype::I32, device)?;
        let keep = greater_equal(
            &complete_3d,
            &add(&top.astype(Dtype::F32, device)?, &scalar_f32(1.0), device)?,
            device,
        )?;
        let unused = Array::from_i32_slice(&[-1], &[1])?;
        rmlx_mlx::where_cond(&keep, &top, &unused, device)
    }
}

fn qwen4_indexer_norm(x: &Array, gamma_f32: &Array, eps: f32, device: Device) -> Result<Array> {
    f32_rms_norm(x, gamma_f32, eps, device)
}

/// Indexed full attention wrapper. QSA's raw indexer state and target K/V
/// advance transactionally: selector append is staged, attention updates K/V,
/// then indexer state commits; an attention error rolls target K/V back.
#[allow(missing_debug_implementations)]
pub(super) struct QsaAttention {
    target: FullAttention,
    indexer: QsaIndexer,
}

impl QsaAttention {
    pub(super) fn new(target: FullAttention, indexer: QsaIndexer) -> Self {
        Self { target, indexer }
    }

    /// The reference runs causal multi-token QSA prefill through the indexed
    /// sparse kernel; mirror that plan so reductions round identically. Decode
    /// (`seq == 1`) and unsupported shapes keep the dense-mask path.
    fn sparse_blocks(
        &self,
        selection: &QsaSelection,
        hidden: &Array,
        offset: i32,
        device: Device,
    ) -> Result<Option<Array>> {
        let seq = hidden.shape().get(1).copied().unwrap_or(0);
        if seq <= 1 || !self.target.sparse_kernel_supported(hidden, device) {
            return Ok(None);
        }
        let _ = offset;
        selection.selected_blocks(&self.indexer, device).map(Some)
    }

    pub(super) fn forward(
        &self,
        hidden: &Array,
        offset: i32,
        cache: Option<&mut QsaIndexerCache>,
        device: Device,
    ) -> Result<Array> {
        let batch = hidden.shape().first().copied().unwrap_or(0);
        let seq = hidden.shape().get(1).copied().unwrap_or(0);
        if batch <= 0 || seq <= 0 || offset < 0 {
            return Err(Error::Model(format!(
                "Qwen4 QSA attention received invalid hidden shape {:?} or offset {offset}",
                hidden.shape()
            )));
        }
        match cache {
            None => {
                let selection = self
                    .indexer
                    .select_text_scores(hidden, None, offset, device)?;
                if let Some(blocks) = self.sparse_blocks(&selection, hidden, offset, device)? {
                    return self.target.forward_qsa_sparse(
                        hidden,
                        offset,
                        None,
                        &blocks,
                        &selection.query_ends,
                        self.indexer.compress_ratio,
                        device,
                    );
                }
                let mask = selection.dense_mask(&self.indexer, device)?;
                self.target.forward_qsa(hidden, offset, None, &mask, device)
            }
            Some(cache) => {
                if cache.offset() != offset {
                    return Err(Error::Model(format!(
                        "Qwen4 QSA attention offset {offset} disagrees with cache offset {}",
                        cache.offset()
                    )));
                }
                let old_offset = offset;
                let selection =
                    self.indexer
                        .select_text_scores(hidden, cache.index_keys(), offset, device)?;
                let blocks = self.sparse_blocks(&selection, hidden, offset, device)?;
                let mask = match blocks {
                    Some(_) => None,
                    None => Some(selection.dense_mask(&self.indexer, device)?),
                };
                let positions = text_position_ids(offset, batch, seq)?;
                let staged = cache.stage_append(&selection.raw_keys, &positions, device)?;
                let attended = match (&blocks, &mask) {
                    (Some(blocks), _) => self.target.forward_qsa_sparse(
                        hidden,
                        offset,
                        Some(cache.kv_mut()),
                        blocks,
                        &selection.query_ends,
                        self.indexer.compress_ratio,
                        device,
                    ),
                    (None, Some(mask)) => {
                        self.target
                            .forward_qsa(hidden, offset, Some(cache.kv_mut()), mask, device)
                    }
                    (None, None) => {
                        Err(Error::Model("Qwen4 QSA produced no attention plan".into()))
                    }
                };
                let output = match attended {
                    Ok(output) => output,
                    Err(error) => {
                        if let Err(rollback_error) = cache.truncate_to(old_offset, device) {
                            return Err(Error::Model(format!(
                                "Qwen4 QSA attention failed ({error}); target-KV rollback also failed ({rollback_error})"
                            )));
                        }
                        return Err(error);
                    }
                };
                if let Err(error) = cache.commit_append(staged) {
                    if let Err(rollback_error) = cache.truncate_to(old_offset, device) {
                        return Err(Error::Model(format!(
                            "Qwen4 QSA indexer commit failed ({error}); target-KV rollback also failed ({rollback_error})"
                        )));
                    }
                    return Err(error);
                }
                Ok(output)
            }
        }
    }
}

fn text_position_ids(offset: i32, batch: i32, seq: i32) -> Result<Array> {
    let count = usize::try_from(batch)
        .ok()
        .and_then(|b| usize::try_from(seq).ok().and_then(|s| b.checked_mul(s)))
        .ok_or_else(|| Error::Model("Qwen4 QSA position count overflow".into()))?;
    let mut values = Vec::with_capacity(count);
    for _ in 0..batch {
        for token in 0..seq {
            values.push(
                offset
                    .checked_add(token)
                    .ok_or_else(|| Error::Model("Qwen4 QSA position overflow".into()))?,
            );
        }
    }
    Array::from_i32_slice(&values, &[batch, seq])
}

/// MLX SDPA in this rMLX version treats U8 masks as additive numeric bias,
/// not as a boolean keep-mask. Convert QSA's allowed-token mask to exact
/// `0/-inf` additive bias before dispatch.
pub(crate) fn mask_to_additive(mask: &Array, dtype: Dtype, device: Device) -> Result<Array> {
    if mask.dtype() != Dtype::U8 {
        return Err(Error::Model(format!(
            "Qwen4 QSA expected a U8 boolean mask, got {:?}",
            mask.dtype()
        )));
    }
    let zero = scalar_f32(0.0).astype(dtype, device)?;
    let blocked = scalar_f32(f32::NEG_INFINITY).astype(dtype, device)?;
    rmlx_mlx::where_cond(mask, &zero, &blocked, device)
}

/// Compute non-negative QSA block scores from normalized, rotary-encoded
/// queries `[batch, heads, query, dim]` and compressed keys
/// `[batch, 1, blocks, dim]`.
pub(super) fn score_blocks(
    queries: &Array,
    compressed_keys: &Array,
    head_dim: usize,
    device: Device,
) -> Result<Array> {
    let q = queries.shape();
    let k = compressed_keys.shape();
    if queries.ndim() != 4
        || compressed_keys.ndim() != 4
        || q[0] != k[0]
        || k[1] != 1
        || q[3] != head_dim as i32
        || k[3] != head_dim as i32
    {
        return Err(Error::Model(format!(
            "Qwen4 QSA score geometry mismatch: query {q:?}, compressed keys {k:?}, head_dim {head_dim}"
        )));
    }
    // Block selection is discrete and sensitive near the top-k boundary; the
    // reference deliberately scores in f32 even when attention tensors are bf16.
    let queries_f32 = queries.astype(Dtype::F32, device)?;
    let compressed_keys_f32 = compressed_keys.astype(Dtype::F32, device)?;
    let keys_t = compressed_keys_f32.transpose(&[0, 1, 3, 2], device)?;
    let dots = matmul(&queries_f32, &keys_t, device)?;
    let positive = maximum(&dots, &scalar_f32(0.0), device)?;
    let across_heads = sum_axis(&positive, 1, device)?;
    divide(&across_heads, &scalar_f32((head_dim as f32).sqrt()), device)
}

/// Construct the QSA allowed-token mask `[batch, 1, query, key]` from block
/// scores `[batch, query, blocks]` and absolute query ends `[batch, query]`.
/// `left_padding` is `[batch]`. For each query, fewer than or equal to
/// `block_topk` visible blocks use ordinary causal attention; otherwise only
/// selected complete blocks and the uncompressed causal tail remain visible.
pub(super) fn build_attention_mask(
    scores: &Array,
    query_ends: &Array,
    left_padding: &Array,
    key_len: usize,
    block_size: usize,
    block_topk: usize,
    device: Device,
) -> Result<Array> {
    if scores.ndim() != 3
        || query_ends.ndim() != 2
        || left_padding.ndim() != 1
        || scores.shape()[0] != query_ends.shape()[0]
        || scores.shape()[1] != query_ends.shape()[1]
        || scores.shape()[0] != left_padding.shape()[0]
        || key_len == 0
        || block_size == 0
        || block_topk == 0
    {
        return Err(Error::Model(format!(
            "Qwen4 QSA mask geometry mismatch: scores {:?}, query ends {:?}, left padding {:?}, key_len {key_len}, block_size {block_size}, topk {block_topk}",
            scores.shape(), query_ends.shape(), left_padding.shape()
        )));
    }

    let batch = scores.shape()[0];
    let seq = scores.shape()[1];
    let block_count = key_len / block_size;
    if scores.shape()[2] != block_count as i32 {
        return Err(Error::Model(format!(
            "Qwen4 QSA expected {block_count} compressed blocks for key length {key_len}, got {}",
            scores.shape()[2]
        )));
    }

    let token_ids =
        arange(0.0, key_len as f64, 1.0, device)?.reshape(&[1, 1, key_len as i32], device)?;
    let token_ends = add(&token_ids, &scalar_f32(1.0), device)?;
    let query_ends = query_ends.astype(Dtype::F32, device)?;
    let left_padding = left_padding.astype(Dtype::F32, device)?;
    let left_2d = expand_dims(&left_padding, 1, device)?;
    let query_ends_3d = expand_dims(&query_ends, 2, device)?;

    let causal_by_query = greater_equal(&query_ends_3d, &token_ends, device)?;
    let not_padding_2d = greater_equal(
        &token_ids.reshape(&[1, key_len as i32], device)?,
        &left_2d,
        device,
    )?;
    let not_padding = expand_dims(&not_padding_2d, 1, device)?;
    let causal = multiply(
        &causal_by_query.astype(Dtype::F32, device)?,
        &not_padding.astype(Dtype::F32, device)?,
        device,
    )?;

    // If no sequence can ever exceed top-k complete blocks, the selector is
    // exactly causal attention and argpartition would only add needless work.
    if block_count <= block_topk {
        return causal
            .astype(Dtype::U8, device)?
            .reshape(&[batch, 1, seq, key_len as i32], device);
    }

    let visible = maximum(
        &rmlx_mlx::subtract(&query_ends, &left_2d, device)?,
        &scalar_f32(0.0),
        device,
    )?;
    let block_width = scalar_f32(block_size as f32);
    let complete_counts = floor_divide(&visible, &block_width, device)?;
    let block_ids = arange(0.0, block_count as f64, 1.0, device)?;
    let block_ids_3d = block_ids.reshape(&[1, 1, block_count as i32], device)?;
    let complete_3d = expand_dims(&complete_counts, 2, device)?;
    // A block is scoreable iff its ID is less than complete_counts.
    let valid_blocks = greater_equal(
        &complete_3d,
        &add(&block_ids_3d, &scalar_f32(1.0), device)?,
        device,
    )?;
    let score_dtype = scores.dtype();
    let masked_scores = rmlx_mlx::where_cond(
        &valid_blocks,
        scores,
        &scalar_f32(f32::NEG_INFINITY).astype(score_dtype, device)?,
        device,
    )?;
    let top_indices = argpartition(&masked_scores, -(block_topk as i32), -1, device)?;
    let selected = top_indices.slice(
        &[0, 0, block_count as i32 - block_topk as i32],
        &[batch, seq, block_count as i32],
        &[1, 1, 1],
        device,
    )?;
    let selected_f = selected.astype(Dtype::F32, device)?;

    // Map each key token to its block relative to its batch row's left pad.
    let tokens_2d = token_ids.reshape(&[1, key_len as i32], device)?;
    let relative_tokens = maximum(
        &rmlx_mlx::subtract(&tokens_2d, &left_2d, device)?,
        &scalar_f32(0.0),
        device,
    )?;
    let token_blocks = floor_divide(&relative_tokens, &block_width, device)?;
    let token_blocks_4d = expand_dims(&expand_dims(&token_blocks, 1, device)?, 3, device)?;
    let selected_blocks_4d = expand_dims(&selected_f, 2, device)?;
    let selected_token_a = greater_equal(&token_blocks_4d, &selected_blocks_4d, device)?;
    let selected_token_b = greater_equal(&selected_blocks_4d, &token_blocks_4d, device)?;
    let selected_token = multiply(
        &selected_token_a.astype(Dtype::F32, device)?,
        &selected_token_b.astype(Dtype::F32, device)?,
        device,
    )?;
    let selected_token = greater_equal(
        &sum_axis(&selected_token, 3, device)?,
        &scalar_f32(1.0),
        device,
    )?;
    let selected_token = multiply(
        &selected_token.astype(Dtype::F32, device)?,
        &not_padding.astype(Dtype::F32, device)?,
        device,
    )?;

    let tail_start = add(
        &left_2d,
        &multiply(&complete_counts, &block_width, device)?,
        device,
    )?;
    let tail_start = expand_dims(&tail_start, 2, device)?;
    let in_tail = multiply(
        &greater_equal(&token_ids, &tail_start, device)?.astype(Dtype::F32, device)?,
        &causal_by_query.astype(Dtype::F32, device)?,
        device,
    )?;
    let sparse_mask = greater_equal(
        &add(&selected_token, &in_tail, device)?,
        &scalar_f32(1.0),
        device,
    )?;
    let use_sparse = greater_equal(
        &complete_counts,
        &scalar_f32((block_topk + 1) as f32),
        device,
    )?;
    let use_sparse = expand_dims(&use_sparse, 2, device)?;
    let allowed = rmlx_mlx::where_cond(
        &use_sparse,
        &sparse_mask.astype(Dtype::F32, device)?,
        &causal,
        device,
    )?;
    allowed
        .astype(Dtype::U8, device)?
        .reshape(&[batch, 1, seq, key_len as i32], device)
}

#[cfg(test)]
mod tests {
    use super::{build_attention_mask, score_blocks, QsaAttention, QsaIndexer};
    use crate::{
        layers::Linear,
        qwen3_5_moe::{attention::FullAttention, layers::Linear as Qwen35Linear},
        qwen4_exp::{config::Qwen4ExpConfig, qsa_cache::QsaIndexerCache},
    };
    use rmlx_core::error::Result;
    use rmlx_mlx::{scaled_dot_product_attention, Array, Device, Dtype};

    fn mask_values(mask: &Array) -> Result<Vec<u8>> {
        mask.eval()?;
        mask.to_bytes()
    }

    #[allow(clippy::unwrap_used, reason = "fixed minimal architecture fixture")]
    fn tiny_config() -> Qwen4ExpConfig {
        let json = r#"{
          "architectures":["Qwen4MoeForConditionalGeneration"],
          "text_config":{
            "num_hidden_layers":1,"hidden_size":4,"num_attention_heads":1,
            "num_key_value_heads":1,"head_dim":4,"vocab_size":16,
            "num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":4,
            "shared_expert_intermediate_size":2,"hc_count":2,"hc_lowrank":2,
            "linear_num_value_heads":2,"linear_num_key_heads":1,
            "linear_key_head_dim":2,"linear_value_head_dim":2,
            "linear_conv_kernel_dim":2,"indexer_n_heads":1,"indexer_kv_heads":1,
            "indexer_head_dim":4,"indexer_budget":2,"indexer_compress_ratio":1,
            "ngram_size":2,"heads_per_ngram":1,"ngram_vocab_size_base":17,
            "ple_embed_dim":2,"ple_layer_ids":[],"ple_conv_kernel_size":1,
            "layer_types":["full_attention"],"rope_parameters":{
              "rope_theta":10000,"partial_rotary_factor":0.5
            },"eos_token_id":2
          }
        }"#;
        let model: rmlx_loader::ModelConfig = serde_json::from_str(json).unwrap();
        let raw: serde_json::Value = serde_json::from_str(json).unwrap();
        Qwen4ExpConfig::from_model_config(&model, None, raw.get("text_config")).unwrap()
    }

    #[test]
    fn text_indexer_projects_raw_keys_and_selects_over_cached_prefix() -> Result<()> {
        let mut config = tiny_config();
        config.indexer_n_heads = 2;
        let mut weight = vec![0.0_f32; 12 * 4];
        for row in 0..12 {
            weight[row * 4 + row % 4] = 1.0;
        }
        let projection = Linear::Plain {
            weight: Array::from_f32_slice(&weight, &[12, 4])?,
        };
        let zero_norm = Array::from_f32_slice(&[0.0; 4], &[4])?;
        let indexer =
            QsaIndexer::from_parts(projection, zero_norm.try_clone()?, zero_norm, &config)?;
        let first = Array::from_f32_slice(&[1.0, 0.2, 0.1, 0.4, 0.1, 1.0, 0.3, 0.2], &[1, 2, 4])?;
        let (first_mask, first_keys) = indexer.select_text_chunk(&first, None, 0, Device::Cpu)?;
        assert_eq!(first_mask.shape(), [1, 1, 2, 2]);
        assert_eq!(first_keys.shape(), [1, 2, 4]);

        let next = Array::from_f32_slice(&[0.2, 0.1, 1.0, 0.3, 0.4, 0.2, 0.1, 1.0], &[1, 2, 4])?;
        let (next_mask, next_keys) =
            indexer.select_text_chunk(&next, Some(&first_keys), 2, Device::Cpu)?;
        assert_eq!(next_mask.shape(), [1, 1, 2, 4]);
        assert_eq!(next_keys.shape(), [1, 2, 4]);
        let mask = mask_values(&next_mask)?;
        assert!(mask.iter().all(|&value| value <= 1));
        Ok(())
    }

    #[test]
    fn qsa_attention_commits_indexer_and_target_kv_together_across_chunks() -> Result<()> {
        let config = tiny_config();
        let mut index_weight = vec![0.0_f32; 8 * 4];
        for row in 0..8 {
            index_weight[row * 4 + row % 4] = 1.0;
        }
        let zero_norm = Array::from_f32_slice(&[0.0; 4], &[4])?;
        let indexer = QsaIndexer::from_parts(
            Linear::Plain {
                weight: Array::from_f32_slice(&index_weight, &[8, 4])?,
            },
            zero_norm.try_clone()?,
            zero_norm,
            &config,
        )?;
        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let identity_linear = || -> Result<Qwen35Linear> {
            Ok(Qwen35Linear::Plain {
                weight: Array::from_f32_slice(&identity, &[4, 4])?,
            })
        };
        let mut q_gate = vec![0.0_f32; 8 * 4];
        for row in 0..8 {
            q_gate[row * 4 + row % 4] = 1.0;
        }
        let target = FullAttention::from_parts(
            Qwen35Linear::Plain {
                weight: Array::from_f32_slice(&q_gate, &[8, 4])?,
            },
            identity_linear()?,
            identity_linear()?,
            identity_linear()?,
            Array::from_f32_slice(&[1.0; 4], &[4])?,
            Array::from_f32_slice(&[1.0; 4], &[4])?,
            1,
            1,
            4,
            0.5,
            config.rope_theta,
            config.rope_dims,
            config.rms_norm_eps,
        );
        let attention = QsaAttention::new(target, indexer);
        // kv-layer-quants: uniform — isolated QSA unit-test cache, not keyed or spilled.
        let mut cache = QsaIndexerCache::new(rmlx_kv_quant::KvCache::with_quant_max_seq(
            rmlx_kv_quant::KvQuant::None,
            16,
        ))?;
        let first = Array::from_f32_slice(&[1.0, 0.2, 0.1, 0.4, 0.1, 1.0, 0.3, 0.2], &[1, 2, 4])?;
        let first_output = attention.forward(&first, 0, Some(&mut cache), Device::Cpu)?;
        assert_eq!(first_output.shape(), [1, 2, 4]);
        assert_eq!(cache.offset(), 2);

        let next = Array::from_f32_slice(&[0.2, 0.1, 1.0, 0.3, 0.4, 0.2, 0.1, 1.0], &[1, 2, 4])?;
        let next_output = attention.forward(&next, 2, Some(&mut cache), Device::Cpu)?;
        assert_eq!(next_output.shape(), [1, 2, 4]);
        assert_eq!(cache.offset(), 4);
        assert_eq!(
            cache.index_keys().expect("committed index keys").shape(),
            [1, 4, 4]
        );
        Ok(())
    }

    #[test]
    fn qsa_boolean_mask_becomes_zero_or_negative_infinity_before_sdpa() -> Result<()> {
        let q = Array::from_f32_slice(&[1.0, 0.0], &[1, 1, 1, 2])?;
        let k = Array::from_f32_slice(&[1.0, 0.0, 1.0, 0.0], &[1, 1, 2, 2])?;
        let v = Array::from_f32_slice(&[2.0, 3.0, 9.0, 9.0], &[1, 1, 2, 2])?;
        let allowed = Array::from_bytes(&[1, 0], &[1, 1, 1, 2], Dtype::U8)?;
        let mask = super::mask_to_additive(&allowed, Dtype::F32, Device::Cpu)?;
        let output =
            scaled_dot_product_attention(&q, &k, &v, 1.0, "array", Some(&mask), Device::Cpu)?;
        let output = output.astype(Dtype::F32, Device::Cpu)?;
        output.eval()?;
        let actual = output.to_bytes()?;
        let values = actual
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert!((values[0] - 2.0).abs() < 1e-5, "SDPA output: {values:?}");
        assert!((values[1] - 3.0).abs() < 1e-5, "SDPA output: {values:?}");
        Ok(())
    }

    #[test]
    fn qsa_score_reduces_positive_head_scores_in_f32() -> Result<()> {
        let query = Array::from_f32_slice(&[2.0, 0.0, -3.0, 0.0], &[1, 2, 1, 2])?;
        let keys = Array::from_f32_slice(&[1.0, 0.0, -1.0, 0.0], &[1, 1, 2, 2])?;
        let scores = score_blocks(&query, &keys, 2, Device::Cpu)?;
        let result = scores.astype(Dtype::F32, Device::Cpu)?;
        result.eval()?;
        let actual = result
            .to_bytes()?
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert!((actual[0] - 2.0 / 2.0_f32.sqrt()).abs() < 1e-6);
        assert!((actual[1] - 3.0 / 2.0_f32.sqrt()).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn qsa_array_mask_matches_reference_selected_blocks_and_tail() -> Result<()> {
        let score_values = [0.2_f32, 4.0, 1.1, 7.0, 0.5];
        let scores = Array::from_f32_slice(&score_values, &[1, 1, 5])?;
        let ends = Array::from_i32_slice(&[13], &[1, 1])?;
        let pads = Array::from_i32_slice(&[0], &[1])?;
        let mask = build_attention_mask(&scores, &ends, &pads, 16, 3, 2, Device::Cpu)?;
        assert_eq!(mask.shape(), [1, 1, 1, 16]);

        // Cross-check vectorized MLX mask construction against the independent
        // scalar oracle; all selection scores are distinct at the top-k edge.
        let (selected, expected) =
            crate::qwen4_exp::qsa_reference::selection_mask(&score_values, 13, 0, 16, 3, 2)?;
        assert_eq!(selected, [1, 3]);
        let expected = expected.into_iter().map(u8::from).collect::<Vec<_>>();
        assert_eq!(mask_values(&mask)?, expected);
        Ok(())
    }

    #[test]
    fn qsa_mask_broadcasts_independent_topk_choices_across_batch_rows() -> Result<()> {
        let scores = Array::from_f32_slice(
            &[
                0.1, 4.0, 1.0, 7.0, 5.0, 1.0, 9.0, 0.2, // batch 0, two queries
                0.1, 4.0, 1.0, 2.0, 0.1, 4.0, 5.0, 2.0, // batch 1, two queries
            ],
            &[2, 2, 4],
        )?;
        let ends = Array::from_i32_slice(&[13, 14, 8, 12], &[2, 2])?;
        let pads = Array::from_i32_slice(&[0, 2], &[2])?;
        let mask = build_attention_mask(&scores, &ends, &pads, 14, 3, 2, Device::Cpu)?;
        assert_eq!(mask.shape(), [2, 1, 2, 14]);
        assert_eq!(
            mask_values(&mask)?,
            [
                // Row 0/query 0: blocks 1 and 3, plus causal tail at token 12.
                0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0,
                // Row 0/query 1: blocks 0 and 2, plus tail at tokens 12-13.
                1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1,
                // Row 1/query 0: only two visible blocks, so causal fallback.
                0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0,
                // Row 1/query 1: blocks 1/2 and the token-11 tail.
                0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0,
            ]
        );
        Ok(())
    }

    #[test]
    fn qsa_array_mask_uses_causal_fallback_and_excludes_left_padding() -> Result<()> {
        let scores = Array::from_f32_slice(&[0.1, 4.0, 1.0, 2.0], &[1, 1, 4])?;
        let ends = Array::from_i32_slice(&[8], &[1, 1])?;
        let pads = Array::from_i32_slice(&[2], &[1])?;
        let mask = build_attention_mask(&scores, &ends, &pads, 14, 3, 2, Device::Cpu)?;
        assert_eq!(
            mask_values(&mask)?,
            [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }
}
