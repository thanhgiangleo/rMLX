use super::read_allocator_memory;
use std::cell::Cell;

#[test]
fn allocator_snapshot_does_not_double_count_an_async_free() {
    // A completion transfers 20 bytes from live to cached between reads.
    // Active-first would report 100 + 30 = 130 for a true total of 110.
    let freed = Cell::new(false);
    let snapshot = read_allocator_memory(
        || {
            freed.set(true);
            Some(10)
        },
        || Some(if freed.get() { 80 } else { 100 }),
    );
    assert_eq!(snapshot.cached_bytes, Some(10));
    assert_eq!(snapshot.active_bytes, Some(80));
    assert!(snapshot
        .active_bytes
        .zip(snapshot.cached_bytes)
        .is_some_and(|(a, c)| a + c <= 110));
}

#[test]
fn allocator_snapshot_keeps_unknown_distinct_from_zero() {
    let snapshot = read_allocator_memory(|| None, || Some(0));
    assert_eq!(snapshot.cached_bytes, None);
    assert_eq!(snapshot.active_bytes, Some(0));
    let snapshot = read_allocator_memory(|| Some(0), || None);
    assert_eq!(snapshot.cached_bytes, Some(0));
    assert_eq!(snapshot.active_bytes, None);
}
