use super::{allocator_json, render_allocator_prometheus};
use rmlx_mlx::AllocatorMemory;

#[test]
fn allocator_metrics_are_process_global_and_separate_from_prompt_cache() {
    let memory = AllocatorMemory {
        active_bytes: Some(100),
        cached_bytes: Some(20),
    };
    assert_eq!(
        allocator_json(&memory),
        serde_json::json!({"active_bytes":100,"cached_bytes":20})
    );
    let mut text = String::new();
    render_allocator_prometheus(&memory, &mut text);
    assert!(text.contains("rmlx_allocator_active_bytes 100\n"));
    assert!(text.contains("rmlx_allocator_cached_bytes 20\n"));
    assert!(!text.contains("model="));
    assert!(!text.contains("rmlx_prompt_cache_bytes"));
}

#[test]
fn allocator_metrics_preserve_unknown_and_zero() {
    let memory = AllocatorMemory {
        active_bytes: None,
        cached_bytes: Some(0),
    };
    assert_eq!(
        allocator_json(&memory),
        serde_json::json!({"active_bytes":null,"cached_bytes":0})
    );
    let mut text = String::new();
    render_allocator_prometheus(&memory, &mut text);
    assert!(!text
        .lines()
        .any(|line| line.starts_with("rmlx_allocator_active_bytes ")));
    assert!(text.contains("rmlx_allocator_cached_bytes 0\n"));
}
