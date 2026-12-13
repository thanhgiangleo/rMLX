use super::qsa_cache::{QsaIndexerCache, QsaIndexerCacheState};
use rmlx_kv_quant::{KvCache, KvQuant};
use rmlx_mlx::{Array, Device};

fn empty_qsa() -> QsaIndexerCache {
    QsaIndexerCache::new(KvCache::with_quant_max_seq(KvQuant::None, 16)).expect("empty QSA cache")
}

fn arrays(keys: &[f32], positions: &[i32], n: i32) -> (Array, Array, Array, Array) {
    let index = Array::from_f32_slice(keys, &[1, n, 2]).expect("index keys");
    let positions = Array::from_i32_slice(positions, &[1, n]).expect("positions");
    let kv_key = Array::from_f32_slice(keys, &[1, 1, n, 2]).expect("KV key");
    let kv_value = Array::from_f32_slice(keys, &[1, 1, n, 2]).expect("KV value");
    (index, positions, kv_key, kv_value)
}

fn append(cache: &mut QsaIndexerCache, keys: &[f32], positions: &[i32], n: i32) {
    let (index, positions, kv_key, kv_value) = arrays(keys, positions, n);
    let staged = cache
        .stage_append(&index, &positions, Device::Cpu)
        .expect("stage indexer state");
    cache
        .kv_mut()
        .update(&kv_key, &kv_value, Device::Cpu)
        .expect("append target KV");
    cache
        .commit_append(staged)
        .expect("commit aligned QSA state");
}

#[test]
fn qsa_auxiliary_state_truncates_in_lockstep_with_target_kv() {
    crate::init_mlx_test_stream();
    let mut cache = empty_qsa();
    append(&mut cache, &[1.0, 2.0, 3.0, 4.0], &[0, 1], 2);
    append(&mut cache, &[5.0, 6.0], &[2], 1);
    assert_eq!(cache.kv().offset(), 3);
    assert_eq!(cache.offset(), 3);

    cache
        .truncate_to(2, Device::Cpu)
        .expect("truncate both cache components");
    assert_eq!(cache.kv().offset(), 2);
    assert_eq!(cache.offset(), 2);
    assert_eq!(cache.index_keys().expect("keys").shape(), [1, 2, 2]);
    assert_eq!(cache.position_ids().expect("positions").shape(), [1, 2]);
}

#[test]
fn qsa_append_is_not_committed_when_target_kv_did_not_advance() {
    crate::init_mlx_test_stream();
    let mut cache = empty_qsa();
    let (index, positions, _, _) = arrays(&[1.0, 2.0], &[0], 1);
    let staged = cache
        .stage_append(&index, &positions, Device::Cpu)
        .expect("stage");
    let error = cache.commit_append(staged).unwrap_err();
    assert!(error.to_string().contains("not aligned"));
    assert_eq!(cache.offset(), 0);
    assert!(cache.index_keys().is_none());
}

#[test]
fn cached_block_summaries_survive_append_but_not_truncate() {
    crate::init_mlx_test_stream();
    let mut cache = empty_qsa();
    append(&mut cache, &[1.0, 2.0, 3.0, 4.0], &[0, 1], 2);
    cache
        .set_block_keys(
            Array::from_f32_slice(&[0.1, 0.2], &[1, 1, 1, 2]).expect("block keys"),
            2,
        )
        .expect("store reusable block key");
    append(&mut cache, &[5.0, 6.0], &[2], 1);
    assert!(cache.block_keys(2).is_some());
    cache.truncate_to(2, Device::Cpu).expect("truncate cache");
    assert!(cache.block_keys(2).is_none());
}

#[test]
fn separate_agent_slots_keep_qsa_indexer_state_isolated() {
    crate::init_mlx_test_stream();
    let mut first = empty_qsa();
    let mut second = empty_qsa();
    append(&mut first, &[1.0, 1.0], &[0], 1);
    append(&mut second, &[9.0, 9.0, 8.0, 8.0], &[0, 1], 2);
    assert_eq!(first.index_keys().expect("first keys").shape(), [1, 1, 2]);
    assert_eq!(second.index_keys().expect("second keys").shape(), [1, 2, 2]);
    assert_eq!(first.offset(), 1);
    assert_eq!(second.offset(), 2);
}

#[test]
fn qsa_state_round_trip_preserves_auxiliary_metadata() {
    crate::init_mlx_test_stream();
    let mut cache = empty_qsa();
    append(&mut cache, &[1.0, 2.0], &[7], 1);
    let restored = QsaIndexerCache::from_state(cache.into_state()).expect("restore cache");
    assert_eq!(restored.kv().offset(), 1);
    assert_eq!(
        restored.index_keys().expect("restored keys").shape(),
        [1, 1, 2]
    );
    assert_eq!(
        restored.position_ids().expect("restored positions").shape(),
        [1, 1]
    );
}

#[test]
fn qsa_restore_rejects_indexer_batch_misaligned_with_positions() {
    crate::init_mlx_test_stream();
    let mut cache = empty_qsa();
    append(&mut cache, &[1.0, 2.0], &[0], 1);
    let state = cache.into_state();
    let malformed = QsaIndexerCacheState {
        kv: state.kv,
        index_keys: state.index_keys,
        position_ids: Some(
            Array::from_i32_slice(&[0, 0], &[2, 1]).expect("mismatched position batch"),
        ),
        block_keys: None,
        block_ratio: None,
    };
    let error = QsaIndexerCache::from_state(malformed)
        .err()
        .expect("malformed QSA state must be rejected");
    assert!(error.to_string().contains("restored positions"));
}

#[test]
fn qsa_restore_rejects_block_summary_with_incompatible_batch_geometry() {
    crate::init_mlx_test_stream();
    let mut cache = empty_qsa();
    append(&mut cache, &[1.0, 2.0], &[0], 1);
    let state = cache.into_state();
    let malformed = QsaIndexerCacheState {
        kv: state.kv,
        index_keys: state.index_keys,
        position_ids: state.position_ids,
        block_keys: Some(
            Array::from_f32_slice(&[0.1, 0.2, 0.3, 0.4], &[2, 1, 1, 2])
                .expect("mismatched block batch"),
        ),
        block_ratio: Some(1),
    };
    let error = QsaIndexerCache::from_state(malformed)
        .err()
        .expect("malformed QSA state must be rejected");
    assert!(error.to_string().contains("restored block keys"));
}

#[test]
fn qsa_positions_promote_text_ids_to_mrope_axes_consistently() {
    crate::init_mlx_test_stream();
    let mut cache = empty_qsa();
    let index_1 = Array::from_f32_slice(&[1.0, 2.0], &[1, 1, 2]).expect("index");
    let pos_3d = Array::from_i32_slice(&[3, 4, 5], &[3, 1, 1]).expect("mrope positions");
    let key_1 = Array::from_f32_slice(&[1.0, 2.0], &[1, 1, 1, 2]).expect("key");
    let value_1 = Array::from_f32_slice(&[1.0, 2.0], &[1, 1, 1, 2]).expect("value");
    let pending = cache
        .stage_append(&index_1, &pos_3d, Device::Cpu)
        .expect("stage first positions");
    cache
        .kv_mut()
        .update(&key_1, &value_1, Device::Cpu)
        .expect("append first KV");
    cache.commit_append(pending).expect("commit first");

    let index_2 = Array::from_f32_slice(&[3.0, 4.0], &[1, 1, 2]).expect("index");
    let pos_2d = Array::from_i32_slice(&[6], &[1, 1]).expect("text position");
    let key_2 = Array::from_f32_slice(&[3.0, 4.0], &[1, 1, 1, 2]).expect("key");
    let value_2 = Array::from_f32_slice(&[3.0, 4.0], &[1, 1, 1, 2]).expect("value");
    let pending = cache
        .stage_append(&index_2, &pos_2d, Device::Cpu)
        .expect("stage mixed-rank positions");
    cache
        .kv_mut()
        .update(&key_2, &value_2, Device::Cpu)
        .expect("append second KV");
    cache.commit_append(pending).expect("commit second");
    assert_eq!(
        cache.position_ids().expect("full positions").shape(),
        [3, 1, 2]
    );
}
