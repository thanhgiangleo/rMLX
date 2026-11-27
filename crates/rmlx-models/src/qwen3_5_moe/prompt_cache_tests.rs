use super::*;

/// Qwen3.5-MoE's policy is hard-gated `ExactOnly` — the shared consume
/// engine must NEVER take the non-hydrated partial-prefix path because the GDN
/// `lin_caches` cannot be block-truncated.
#[test]
fn arch_policy_is_exact_only() {
    assert_eq!(PROMPT_CACHE.policy(), ReusePolicy::ExactOnly);
}

/// The checkpoint lands on a block boundary, short of the end by at least the
/// margin, and a prompt too short to hold one gets none.
#[test]
#[allow(
    clippy::expect_used,
    reason = "test assertion: every listed length is long enough to hold a checkpoint"
)]
fn checkpoint_position_is_block_aligned_and_short_of_the_end() {
    use rmlx_kv_ssd::BLOCK_TOKENS;
    // Too short: nothing at or under one block plus the margin.
    assert_eq!(checkpoint_position(0), None);
    assert_eq!(checkpoint_position(BLOCK_TOKENS), None);
    assert_eq!(
        checkpoint_position(BLOCK_TOKENS + CHECKPOINT_TAIL_MARGIN - 1),
        None
    );
    // The first prompt that can hold one block.
    assert_eq!(
        checkpoint_position(BLOCK_TOKENS + CHECKPOINT_TAIL_MARGIN),
        Some(BLOCK_TOKENS)
    );
    for len in [300usize, 777, 2048, 9_597, 18_656, 73_379] {
        let p = checkpoint_position(len).expect("long enough");
        assert_eq!(p % BLOCK_TOKENS, 0, "len {len}: not block aligned");
        assert!(
            p + CHECKPOINT_TAIL_MARGIN <= len,
            "len {len}: margin not kept"
        );
        assert!(
            len - p < BLOCK_TOKENS + CHECKPOINT_TAIL_MARGIN,
            "len {len}: checkpoint {p} leaves more than one block + margin to re-prefill"
        );
    }
}

/// A checkpoint entry answers the strict-prefix hook with no SSD flag, and
/// never for an equal-length or divergent prompt.
#[test]
#[allow(
    clippy::indexing_slicing,
    reason = "test-only: index 100 is inside the 512+ token prompt just built"
)]
fn prefix_only_entry_reuses_a_strict_prefix_without_the_ssd_flag() {
    let stored: Vec<u32> = (1..=512).collect();
    let mut entry = Qwen35MoeEntry {
        prompt_token_ids: stored.clone(),
        block_hashes: vec![],
        kv_caches: vec![],
        lin_caches: vec![],
        first_id: 0,
        first_piece: String::new(),
        kv_quant: None,
        is_ssd_hydrated: false,
        is_prefix_only: true,
    };
    let mut longer = stored.clone();
    longer.extend(1000..1100);
    assert_eq!(
        entry.is_reusable_prefix_of(&longer, false, 2),
        Some(ReuseKind::StrictPrefix { prefix_len: 512 })
    );
    assert_eq!(
        entry.is_reusable_prefix_of(&stored, false, 2),
        None,
        "equal length"
    );
    let mut divergent = longer.clone();
    divergent[100] = 99_999;
    assert_eq!(entry.is_reusable_prefix_of(&divergent, false, 1), None);
    // Without the flag the same entry is not reusable (ExactOnly arm).
    entry.is_prefix_only = false;
    assert_eq!(entry.is_reusable_prefix_of(&longer, false, 2), None);
}
