//! QSA cache metadata kept in lockstep with its target K/V cache.
//!
#![allow(
    dead_code,
    reason = "some state-transfer hooks await prefix-cache and SSD integration; live decode uses the transactional append path"
)]
#![allow(
    clippy::indexing_slicing,
    reason = "tensor ranks are validated at each API boundary before fixed-rank shape indexing"
)]

//! Qwen4's selector consumes unquantized indexer keys and original positions,
//! even when attention K/V are quantized. These cannot be reconstructed from
//! the compressed K/V cache after truncation or SSD hydration.

use rmlx_core::error::{Error, Result};
use rmlx_kv_quant::KvCache;
use rmlx_mlx::{broadcast_to, concatenate, expand_dims, Array, Device};

/// One layer's target K/V cache plus the auxiliary state required by QSA.
#[allow(missing_debug_implementations)]
pub(super) struct QsaIndexerCache {
    kv: KvCache,
    index_keys: Option<Array>,
    position_ids: Option<Array>,
    /// Cached normalized, rotary-encoded keys for complete compressed blocks.
    block_keys: Option<Array>,
    block_ratio: Option<usize>,
    index_offset: i32,
}

/// An uncommitted indexer append. Commit only after the corresponding K/V
/// append succeeds, so an attention-cache error cannot leave the two offsets
/// divergent.
#[allow(missing_debug_implementations)]
pub(super) struct QsaIndexerCacheState {
    pub(super) kv: KvCache,
    pub(super) index_keys: Option<Array>,
    pub(super) position_ids: Option<Array>,
    pub(super) block_keys: Option<Array>,
    pub(super) block_ratio: Option<usize>,
}

#[allow(missing_debug_implementations)]
pub(super) struct QsaIndexerAppend {
    expected_before: i32,
    appended_tokens: i32,
    index_keys: Array,
    position_ids: Array,
}

impl QsaIndexerCache {
    /// Create an empty QSA cache around an empty target KV cache.
    pub(super) fn new(kv: KvCache) -> Result<Self> {
        if kv.offset() != 0 {
            return Err(Error::Model(format!(
                "Qwen4 QSA cache: cannot attach empty indexer state to target KV offset {}",
                kv.offset()
            )));
        }
        Ok(Self {
            kv,
            index_keys: None,
            position_ids: None,
            block_keys: None,
            block_ratio: None,
            index_offset: 0,
        })
    }

    /// Restore a cache after an in-memory or SSD tier round trip. Auxiliary
    /// indexer state is mandatory for every non-empty QSA prefix.
    pub(super) fn from_state(state: QsaIndexerCacheState) -> Result<Self> {
        let offset = state.kv.offset();
        let index_shape = state.index_keys.as_ref().map(Array::shape);
        let position_shape = state.position_ids.as_ref().map(Array::shape);
        let block_shape = state.block_keys.as_ref().map(Array::shape);
        validate_restored_state_shapes(
            offset,
            index_shape.as_deref(),
            position_shape.as_deref(),
            block_shape.as_deref(),
            state.block_ratio,
        )?;
        Ok(Self {
            kv: state.kv,
            index_keys: state.index_keys,
            position_ids: state.position_ids,
            block_keys: state.block_keys,
            block_ratio: state.block_ratio,
            index_offset: offset,
        })
    }

    /// Move the full cache state out for an SSD/prefix-cache tier.
    pub(super) fn into_state(self) -> QsaIndexerCacheState {
        QsaIndexerCacheState {
            kv: self.kv,
            index_keys: self.index_keys,
            position_ids: self.position_ids,
            block_keys: self.block_keys,
            block_ratio: self.block_ratio,
        }
    }

    /// Switch the target K/V store into its bulk-prefill mode.
    pub(super) fn enter_prefill(&mut self) {
        self.kv.enter_prefill();
    }

    /// Finalize bulk prefill before a subsequent decode step.
    pub(super) fn exit_prefill(&mut self, device: Device) -> Result<()> {
        self.kv.exit_prefill(device)
    }

    /// Materialize pending prefill cache writes between prompt chunks.
    pub(super) fn eval_prefill_state(&self) -> Result<()> {
        self.kv.eval_prefill_state()
    }

    /// Borrow the target K/V cache for attention update/read operations.
    pub(super) fn kv(&self) -> &KvCache {
        &self.kv
    }

    /// Mutably borrow the target K/V cache. Any append must be paired with a
    /// staged indexer append and committed before returning to the decode loop.
    pub(super) fn kv_mut(&mut self) -> &mut KvCache {
        &mut self.kv
    }

    /// Total resident request state: target K/V plus selector keys, positions,
    /// and reusable compressed block summaries.
    pub(super) fn resident_bytes(&self) -> u64 {
        self.kv
            .resident_bytes()
            .saturating_add(array_bytes(self.index_keys.as_ref()))
            .saturating_add(array_bytes(self.position_ids.as_ref()))
            .saturating_add(array_bytes(self.block_keys.as_ref()))
    }

    /// Number of indexer rows currently aligned with target K/V.
    pub(super) fn offset(&self) -> i32 {
        self.index_offset
    }

    /// Borrow all raw index keys accumulated so far.
    pub(super) fn index_keys(&self) -> Option<&Array> {
        self.index_keys.as_ref()
    }

    /// Borrow the original (2-D or MRoPE 3-D) token position IDs.
    pub(super) fn position_ids(&self) -> Option<&Array> {
        self.position_ids.as_ref()
    }

    /// Borrow reusable compressed index keys, if their ratio matches.
    pub(super) fn block_keys(&self, ratio: usize) -> Option<&Array> {
        (self.block_ratio == Some(ratio))
            .then_some(self.block_keys.as_ref())
            .flatten()
    }

    /// Stage a chunk's indexer keys and positions without mutating cache state.
    /// The returned tensors include the complete prefix and are suitable for
    /// selection. `commit_append` must follow only after target KV advances.
    pub(super) fn stage_append(
        &self,
        keys: &Array,
        positions: &Array,
        device: Device,
    ) -> Result<QsaIndexerAppend> {
        validate_index_chunk(keys, positions)?;
        if self.kv.offset() != self.index_offset {
            return Err(Error::Model(format!(
                "Qwen4 QSA cache divergence before append: KV={}, indexer={}",
                self.kv.offset(),
                self.index_offset
            )));
        }
        if let Some(previous) = &self.index_keys {
            if previous.shape()[0] != keys.shape()[0]
                || previous.shape()[2] != keys.shape()[2]
                || self.position_ids.as_ref().is_none_or(|old| {
                    old.ndim() == 3
                        && positions.ndim() == 3
                        && old.shape()[0] != positions.shape()[0]
                })
            {
                return Err(Error::Model(
                    "Qwen4 QSA append batch/head geometry changed within one cache".into(),
                ));
            }
        }
        let appended_tokens = keys.shape()[1];
        let index_keys = match &self.index_keys {
            Some(previous) => concatenate(&[previous, keys], 1, device)?,
            None => keys.try_clone()?,
        };
        let full_positions = match &self.position_ids {
            Some(previous) => {
                let (previous, current) = normalize_position_ranks(previous, positions, device)?;
                concatenate(&[&previous, &current], current.ndim() as i32 - 1, device)?
            }
            None => positions.try_clone()?,
        };
        Ok(QsaIndexerAppend {
            expected_before: self.index_offset,
            appended_tokens,
            index_keys,
            position_ids: full_positions,
        })
    }

    /// Commit staged indexer state after matching target K/V has been appended.
    pub(super) fn commit_append(&mut self, append: QsaIndexerAppend) -> Result<()> {
        if append.expected_before != self.index_offset {
            return Err(Error::Model(format!(
                "Qwen4 QSA stale append: staged at {}, current indexer offset is {}",
                append.expected_before, self.index_offset
            )));
        }
        let expected = self
            .index_offset
            .checked_add(append.appended_tokens)
            .ok_or_else(|| Error::Model("Qwen4 QSA cache offset overflow".into()))?;
        if self.kv.offset() != expected {
            return Err(Error::Model(format!(
                "Qwen4 QSA append not aligned: expected target KV offset {expected}, got {}",
                self.kv.offset()
            )));
        }
        if append.index_keys.shape()[1] != expected
            || append.position_ids.shape()[append.position_ids.ndim() - 1] != expected
        {
            return Err(Error::Model(
                "Qwen4 QSA append produced misaligned indexer tensors".into(),
            ));
        }
        self.index_keys = Some(append.index_keys);
        self.position_ids = Some(append.position_ids);
        self.index_offset = expected;
        // Existing block summaries cover an unchanged prefix and remain valid;
        // the selector can append summaries for any newly completed blocks.
        Ok(())
    }

    /// Cache block summaries for reuse by later prefill chunks. They are
    /// derived data, so truncate/reset always invalidates them.
    pub(super) fn set_block_keys(&mut self, keys: Array, ratio: usize) -> Result<()> {
        if ratio == 0
            || keys.ndim() != 4
            || keys.shape()[0] <= 0
            || keys.shape()[1] != 1
            || keys.shape()[2] <= 0
            || keys.shape()[3] <= 0
        {
            return Err(Error::Model(
                "Qwen4 QSA block keys require [batch, 1, blocks, head_dim] and positive ratio"
                    .into(),
            ));
        }
        let Some(index_keys) = self.index_keys.as_ref() else {
            return Err(Error::Model(
                "Qwen4 QSA block keys require committed indexer keys".into(),
            ));
        };
        let complete_blocks = usize::try_from(self.index_offset)
            .map_err(|_| Error::Model("Qwen4 QSA index offset is negative".into()))?
            / ratio;
        if keys.shape()[0] != index_keys.shape()[0]
            || keys.shape()[3] != index_keys.shape()[2]
            || usize::try_from(keys.shape()[2]).ok() != Some(complete_blocks)
        {
            return Err(Error::Model(format!(
                "Qwen4 QSA block keys do not match committed indexer geometry: blocks={:?}, index_keys={:?}, ratio={ratio}",
                keys.shape(),
                index_keys.shape()
            )));
        }
        self.block_keys = Some(keys);
        self.block_ratio = Some(ratio);
        Ok(())
    }

    /// Roll target K/V and all token-aligned indexer state back together.
    pub(super) fn truncate_to(&mut self, target: i32, device: Device) -> Result<()> {
        if self.kv.offset() != self.index_offset {
            return Err(Error::Model(format!(
                "Qwen4 QSA cache divergence before truncate: KV={}, indexer={}",
                self.kv.offset(),
                self.index_offset
            )));
        }
        if target < 0 || target > self.index_offset || !self.kv.can_truncate_to(target) {
            return Err(Error::Model(format!(
                "Qwen4 QSA cache cannot truncate aligned prefix {} to {target}",
                self.index_offset
            )));
        }
        let truncated_keys = self
            .index_keys
            .as_ref()
            .map(|keys| truncate_token_axis(keys, target, 1, device))
            .transpose()?;
        let truncated_positions = self
            .position_ids
            .as_ref()
            .map(|positions| {
                truncate_token_axis(positions, target, positions.ndim() as i32 - 1, device)
            })
            .transpose()?;
        self.kv.truncate_to(target)?;
        self.index_keys = truncated_keys;
        self.position_ids = truncated_positions;
        self.index_offset = target;
        self.block_keys = None;
        self.block_ratio = None;
        Ok(())
    }

    /// Clear both target and auxiliary state for a new request in the slot.
    pub(super) fn reset(&mut self) {
        self.kv.reset();
        self.index_keys = None;
        self.position_ids = None;
        self.block_keys = None;
        self.block_ratio = None;
        self.index_offset = 0;
    }
}

fn validate_restored_state_shapes(
    offset: i32,
    index_keys: Option<&[i32]>,
    position_ids: Option<&[i32]>,
    block_keys: Option<&[i32]>,
    block_ratio: Option<usize>,
) -> Result<()> {
    match (index_keys, position_ids) {
        (Some(keys), Some(positions)) => {
            if offset <= 0 || keys.len() != 3 || keys[0] <= 0 || keys[1] != offset || keys[2] <= 0 {
                return Err(Error::Model(format!(
                    "Qwen4 QSA restored index keys do not match target KV offset {offset}: {keys:?}"
                )));
            }
            let positions_match = match positions {
                [batch, seq] => *batch == keys[0] && *seq == offset,
                [axes, batch, seq] => *axes > 0 && *batch == keys[0] && *seq == offset,
                _ => false,
            };
            if !positions_match {
                return Err(Error::Model(format!(
                    "Qwen4 QSA restored positions do not match index-key geometry {keys:?}: {positions:?}"
                )));
            }
        }
        (None, None) if offset == 0 => {}
        _ => {
            return Err(Error::Model(format!(
                "Qwen4 QSA restored state does not match target KV offset {offset}"
            )))
        }
    }

    match (block_keys, block_ratio, index_keys) {
        (Some(blocks), Some(ratio), Some(indices)) => {
            let expected_blocks = usize::try_from(offset)
                .map_err(|_| Error::Model("Qwen4 QSA restored offset is negative".into()))?
                .checked_div(ratio)
                .ok_or_else(|| {
                    Error::Model("Qwen4 QSA restored block-key ratio must be positive".into())
                })?;
            if blocks.len() != 4
                || blocks[0] != indices[0]
                || blocks[1] != 1
                || usize::try_from(blocks[2]).ok() != Some(expected_blocks)
                || blocks[3] != indices[2]
            {
                return Err(Error::Model(format!(
                    "Qwen4 QSA restored block keys do not match complete-block geometry (expected {expected_blocks}): blocks={blocks:?}, index_keys={indices:?}"
                )));
            }
        }
        (None, None, _) => {}
        _ => {
            return Err(Error::Model(
                "Qwen4 QSA restored block-key state is incomplete or lacks index keys".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod restored_state_shape_tests {
    use super::validate_restored_state_shapes;

    #[test]
    fn accepts_empty_and_text_or_mrope_prefixes() {
        assert!(validate_restored_state_shapes(0, None, None, None, None).is_ok());
        assert!(
            validate_restored_state_shapes(4, Some(&[2, 4, 8]), Some(&[2, 4]), None, None).is_ok()
        );
        assert!(validate_restored_state_shapes(
            4,
            Some(&[2, 4, 8]),
            Some(&[3, 2, 4]),
            Some(&[2, 1, 2, 8]),
            Some(2),
        )
        .is_ok());
    }

    #[test]
    fn rejects_position_batch_mismatch_and_invalid_position_rank() {
        assert!(
            validate_restored_state_shapes(2, Some(&[1, 2, 4]), Some(&[2, 2]), None, None).is_err()
        );
        assert!(
            validate_restored_state_shapes(2, Some(&[1, 2, 4]), Some(&[2]), None, None).is_err()
        );
    }

    #[test]
    fn rejects_incomplete_or_misaligned_block_summaries() {
        let index = Some(&[1, 4, 8][..]);
        let positions = Some(&[1, 4][..]);
        assert!(
            validate_restored_state_shapes(4, index, positions, Some(&[2, 1, 2, 8]), Some(2))
                .is_err()
        );
        assert!(
            validate_restored_state_shapes(4, index, positions, Some(&[1, 1, 1, 8]), Some(2))
                .is_err()
        );
        assert!(
            validate_restored_state_shapes(4, index, positions, Some(&[1, 1, 2, 8]), Some(0))
                .is_err()
        );
    }
}

fn validate_index_chunk(keys: &Array, positions: &Array) -> Result<()> {
    if keys.ndim() != 3 || keys.shape()[1] <= 0 || keys.shape()[2] <= 0 {
        return Err(Error::Model(format!(
            "Qwen4 QSA index keys must be [batch, seq, dim], got {:?}",
            keys.shape()
        )));
    }
    let p = positions.shape();
    let valid_positions = match p.len() {
        2 => p[0] == keys.shape()[0] && p[1] == keys.shape()[1],
        3 => p[1] == keys.shape()[0] && p[2] == keys.shape()[1],
        _ => false,
    };
    if !valid_positions {
        return Err(Error::Model(format!(
            "Qwen4 QSA positions must be [batch, seq] or [axes, batch, seq], got {p:?} for keys {:?}",
            keys.shape()
        )));
    }
    Ok(())
}

fn normalize_position_ranks(
    previous: &Array,
    current: &Array,
    device: Device,
) -> Result<(Array, Array)> {
    match (previous.ndim(), current.ndim()) {
        (2, 2) | (3, 3) => Ok((previous.try_clone()?, current.try_clone()?)),
        (3, 2) => {
            let axes = previous.shape()[0];
            let current = broadcast_to(
                &expand_dims(current, 0, device)?,
                &[axes, current.shape()[0], current.shape()[1]],
                device,
            )?;
            Ok((previous.try_clone()?, current))
        }
        (2, 3) => {
            let previous = broadcast_to(
                &expand_dims(previous, 0, device)?,
                &[current.shape()[0], previous.shape()[0], previous.shape()[1]],
                device,
            )?;
            Ok((previous, current.try_clone()?))
        }
        _ => Err(Error::Model(format!(
            "Qwen4 QSA position rank must be 2 or 3, got {} and {}",
            previous.ndim(),
            current.ndim()
        ))),
    }
}

fn truncate_token_axis(array: &Array, target: i32, axis: i32, device: Device) -> Result<Array> {
    let starts = vec![0_i32; array.ndim()];
    let mut ends = array.shape();
    let strides = vec![1_i32; array.ndim()];
    let normalized_axis = if axis < 0 {
        usize::try_from(array.ndim() as i32 + axis)
            .map_err(|_| Error::Model("Qwen4 QSA invalid token axis".into()))?
    } else {
        usize::try_from(axis).map_err(|_| Error::Model("Qwen4 QSA invalid token axis".into()))?
    };
    let Some(end) = ends.get_mut(normalized_axis) else {
        return Err(Error::Model("Qwen4 QSA invalid token axis".into()));
    };
    if target > *end {
        return Err(Error::Model(format!(
            "Qwen4 QSA truncate target {target} exceeds tensor token length {end}"
        )));
    }
    *end = target;
    array.slice(&starts, &ends, &strides, device)
}

fn array_bytes(array: Option<&Array>) -> u64 {
    let Some(array) = array else { return 0 };
    let element_bytes: u64 = match array.dtype() {
        rmlx_mlx::Dtype::F32 | rmlx_mlx::Dtype::I32 | rmlx_mlx::Dtype::U32 => 4,
        rmlx_mlx::Dtype::Bf16 | rmlx_mlx::Dtype::F16 => 2,
        rmlx_mlx::Dtype::U8 => 1,
    };
    array
        .shape()
        .into_iter()
        .try_fold(element_bytes, |bytes, dim| {
            u64::try_from(dim)
                .ok()
                .and_then(|dim| bytes.checked_mul(dim))
        })
        .unwrap_or(u64::MAX)
}
