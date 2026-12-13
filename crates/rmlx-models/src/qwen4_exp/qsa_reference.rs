//! Small host-side oracle for Qwen4 QSA selector semantics.
//!
//! This is intentionally test-only: it provides an independent, readable
//! oracle for the discrete block-selection and mask contract, used to check the
//! production MLX/Metal selector without reusing its vectorized implementation.

use rmlx_core::error::{Error, Result};

/// QSA block score: sum over heads of positive query/key dot products, scaled
/// by `sqrt(head_dim)`, matching `Qwen4ExpQSAIndexer.select_from_projected`.
pub(super) fn block_scores(queries: &[Vec<f32>], block_keys: &[Vec<f32>]) -> Result<Vec<f32>> {
    if queries.is_empty() || block_keys.is_empty() {
        return Err(Error::Model(
            "Qwen4 QSA reference requires query heads and compressed keys".into(),
        ));
    }
    let head_dim = queries[0].len();
    if head_dim == 0
        || queries.iter().any(|head| head.len() != head_dim)
        || block_keys.iter().any(|key| key.len() != head_dim)
    {
        return Err(Error::Model(
            "Qwen4 QSA reference query/key head dimensions do not match".into(),
        ));
    }
    let scale = (head_dim as f32).sqrt().recip();
    Ok(block_keys
        .iter()
        .map(|key| {
            queries
                .iter()
                .map(|query| {
                    let dot = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>();
                    dot.max(0.0)
                })
                .sum::<f32>()
                * scale
        })
        .collect())
}

/// Select visible compressed blocks and construct one QSA token mask.
///
/// Score ties are resolved by lower block ID first. The production `argpartition`
/// may choose a different member of a tied boundary; parity fixtures should use
/// distinct boundary scores, as this helper does.
pub(super) fn selection_mask(
    scores: &[f32],
    query_end: usize,
    left_padding: usize,
    key_len: usize,
    block_size: usize,
    block_topk: usize,
) -> Result<(Vec<usize>, Vec<bool>)> {
    if block_size == 0 || block_topk == 0 || key_len == 0 || scores.is_empty() {
        return Err(Error::Model(
            "Qwen4 QSA reference has an empty score or invalid geometry".into(),
        ));
    }
    if query_end > key_len || left_padding > query_end {
        return Err(Error::Model(
            "Qwen4 QSA reference query range is outside cached keys".into(),
        ));
    }
    let visible = query_end.saturating_sub(left_padding);
    let complete_count = visible / block_size;
    if complete_count > scores.len() {
        return Err(Error::Model(
            "Qwen4 QSA reference lacks scores for a complete visible block".into(),
        ));
    }

    let mut mask = vec![false; key_len];
    let mut selected = Vec::new();
    if complete_count <= block_topk {
        mask[left_padding..query_end].fill(true);
        return Ok((selected, mask));
    }

    selected.extend(0..complete_count);
    selected.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    selected.truncate(block_topk);
    selected.sort_unstable();

    for &block in &selected {
        let start = left_padding + block * block_size;
        let end = start.saturating_add(block_size).min(key_len);
        mask[start..end].fill(true);
    }
    let tail_start = left_padding + complete_count * block_size;
    mask[tail_start.min(key_len)..query_end].fill(true);
    Ok((selected, mask))
}

#[cfg(test)]
mod tests {
    use super::{block_scores, selection_mask};

    #[test]
    fn scores_relu_each_head_before_reduction_and_scale_by_head_width() {
        // One head contributes a positive score and another a negative one;
        // QSA clamps per-head products before summing rather than clamping sum.
        let queries = vec![vec![2.0, 0.0], vec![-3.0, 0.0]];
        let keys = vec![vec![1.0, 0.0], vec![-1.0, 0.0]];
        let scores = block_scores(&queries, &keys).expect("scores");
        assert!((scores[0] - 2.0 / 2.0_f32.sqrt()).abs() < 1e-6);
        assert!((scores[1] - 3.0 / 2.0_f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn sparse_mask_keeps_selected_blocks_and_uncompressed_causal_tail() {
        let (selected, mask) =
            selection_mask(&[0.2, 4.0, 1.1, 7.0], 13, 0, 16, 3, 2).expect("mask");
        assert_eq!(selected, [1, 3]);
        assert_eq!(
            mask,
            [
                false, false, false, true, true, true, // block 1 selected
                false, false, false, true, true, true, // block 3 selected
                true, false, false, false, // token 12 is the causal tail
            ]
        );
    }

    #[test]
    fn selector_uses_full_causal_attention_until_more_than_topk_blocks_exist() {
        let (selected, mask) = selection_mask(&[9.0, 1.0, 2.0], 8, 0, 10, 4, 2).expect("mask");
        assert!(selected.is_empty());
        assert_eq!(
            mask,
            [true; 8].into_iter().chain([false; 2]).collect::<Vec<_>>()
        );
    }

    #[test]
    fn partial_final_block_is_kept_as_causal_tail() {
        let (_, mask) = selection_mask(&[0.1, 1.0, 5.0], 11, 0, 12, 4, 1).expect("mask");
        assert_eq!(
            mask,
            [false, false, false, false, true, true, true, true, true, true, true, false,]
        );
    }

    #[test]
    fn left_padding_is_excluded_and_block_offsets_start_after_padding() {
        let (selected, mask) =
            selection_mask(&[0.1, 4.0, 1.0], 12, 2, 14, 3, 1).expect("padded mask");
        assert_eq!(selected, [1]);
        assert_eq!(
            mask,
            [
                false, false, // left padding is never visible
                false, false, false, // first complete block not selected
                true, true, true, // selected block 1
                false, false, false, // complete block 2 not selected
                true,  // incomplete causal tail
                false, false, // future tokens
            ]
        );
    }

    #[test]
    fn rejects_invalid_geometry_and_missing_visible_block_scores() {
        assert!(selection_mask(&[], 1, 0, 2, 1, 1).is_err());
        assert!(selection_mask(&[1.0], 4, 0, 4, 2, 1).is_err());
        assert!(selection_mask(&[1.0], 2, 3, 4, 2, 1).is_err());
    }
}
