use std::collections::BTreeMap;

use super::ple_storage::PleMmapTable;
use rmlx_mlx::{Array, Device};
use safetensors::tensor::TensorView;
use tempfile::tempdir;

#[test]
fn mmap_ple_reads_only_requested_affine_q4_rows_and_bounds_cache() {
    crate::init_mlx_test_stream();
    let root = tempdir().expect("temporary model directory");
    let prefix = "language_model.model.layers.1";
    let stem = format!("{prefix}.ple.ple_embedding.ngram_embedding.shards.0");

    let weight = vec![0_u8; 3 * 8 * 4]; // [3, 8] U32, 64-wide Q4 rows.
    let scales = [0x80_u8, 0x3f, 0x80, 0x3f, 0x80, 0x3f]; // BF16 ones.
    let biases = [0_u8, 0_u8, 0_u8, 0x40, 0_u8, 0_u8]; // BF16 [0, 2, 0].
    let views = [
        (
            format!("{stem}.weight"),
            TensorView::new(safetensors::Dtype::U32, vec![3, 8], &weight).expect("weight tensor"),
        ),
        (
            format!("{stem}.scales"),
            TensorView::new(safetensors::Dtype::BF16, vec![3, 1], &scales).expect("scale tensor"),
        ),
        (
            format!("{stem}.biases"),
            TensorView::new(safetensors::Dtype::BF16, vec![3, 1], &biases).expect("bias tensor"),
        ),
    ];
    let bytes = safetensors::serialize(views, None).expect("serialize safetensors");
    std::fs::write(root.path().join("model-00001-of-00001.safetensors"), bytes)
        .expect("write safetensors");

    let mut weight_map = BTreeMap::new();
    for component in ["weight", "scales", "biases"] {
        weight_map.insert(
            format!("{stem}.{component}"),
            "model-00001-of-00001.safetensors",
        );
    }
    let index_json = serde_json::json!({ "weight_map": weight_map });
    std::fs::write(
        root.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&index_json).expect("serialize shard index"),
    )
    .expect("write shard index");

    let table = PleMmapTable::open(root.path(), "model.layers.1", 1, Some(3), Some(64))
        .expect("open mmap table");
    assert_eq!(table.row_count(), 3);
    assert_eq!(table.row_width(), 64);

    let got = table.lookup(&[1, 0, 0], Device::Cpu).expect("lookup rows");
    Array::eval(&got).expect("evaluate dequantized rows");
    assert_eq!(got.shape(), [3, 64]);
    let bytes = got.to_bytes().expect("read result bytes");
    let values: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|word| u16::from_le_bytes([word[0], word[1]]))
        .collect();
    assert!(values[..64].iter().all(|&v| v == 0x4000)); // BF16 2.0
    assert!(values[64..128].iter().all(|&v| v == 0));
    assert!(values[128..].iter().all(|&v| v == 0));

    let stats = table.stats().expect("PLE lookup stats");
    assert_eq!(stats.lookups, 1);
    assert_eq!(stats.rows, 3);
    assert_eq!(stats.cache_misses, 2);
    assert_eq!(stats.cache_hits, 1);
    assert_eq!(stats.bytes_read, 2 * (32 + 4));

    let token_embeddings = table
        .lookup_token_rows(&[vec![vec![1, 0], vec![0, 1]]], Device::Cpu)
        .expect("resolve per-token PLE heads");
    assert_eq!(token_embeddings.shape(), [1, 2, 128]);
    Array::eval(&token_embeddings).expect("evaluate per-token PLE embeddings");
    let token_bytes = token_embeddings.to_bytes().expect("read token embeddings");
    let token_values = token_bytes
        .chunks_exact(2)
        .map(|word| u16::from_le_bytes([word[0], word[1]]))
        .collect::<Vec<_>>();
    assert!(token_values[..64].iter().all(|&v| v == 0x4000));
    assert!(token_values[64..192].iter().all(|&v| v == 0));
    assert!(token_values[192..].iter().all(|&v| v == 0x4000));
    let stats = table.stats().expect("cumulative PLE lookup stats");
    assert_eq!(stats.lookups, 2);
    assert_eq!(stats.rows, 7);

    let lru = PleMmapTable::open(root.path(), "model.layers.1", 2, Some(3), Some(64))
        .expect("open two-row LRU table");
    // Touch row 1 after 0, so row 0 (not row 1) is evicted when row 2 arrives.
    let rows = lru
        .lookup(&[1, 0, 1, 2, 1], Device::Cpu)
        .expect("exercise LRU order");
    Array::eval(&rows).expect("evaluate LRU sequence");
    let stats = lru.stats().expect("LRU stats");
    assert_eq!(stats.lookups, 1);
    assert_eq!(stats.rows, 5);
    assert_eq!(stats.cache_hits, 2);
    assert_eq!(stats.cache_misses, 3);
    assert_eq!(stats.bytes_read, 3 * (32 + 4));
}

#[test]
#[ignore = "requires the local Qwen4-35B-A3B MLX checkpoint fixture"]
fn maps_real_qwen4_ple_checkpoint_without_materializing_the_table() {
    crate::init_mlx_test_stream();
    let root = std::env::var_os("QWEN4_PLE_FIXTURE")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_PLE_FIXTURE to a local checkpoint directory");
    let table = PleMmapTable::open(
        &root,
        "language_model.model.layers.1",
        2,
        Some(160_003_584),
        Some(128),
    )
    .expect("map the real PLE tensors");
    assert_eq!(table.row_count(), 160_003_584);
    assert_eq!(table.row_width(), 128);
    let rows = table
        .lookup(&[0, 80_001_792], Device::Cpu)
        .expect("read two PLE rows");
    assert_eq!(rows.shape(), [2, 128]);
    let stats = table.stats().expect("read lookup stats");
    assert_eq!(stats.cache_misses, 2);
    assert_eq!(stats.bytes_read, 144);
}

/// Component microbenchmark for the real PLE table. It measures mmap-backed
/// random-row lookup/dequantization with and without the bounded packed-row
/// cache; it is not a serving benchmark and stays opt-in.
#[test]
#[ignore = "component microbenchmark; requires the local checkpoint and explicit host runtime"]
fn benchmarks_real_qwen4_ple_random_row_lookup() {
    use std::time::Instant;

    crate::init_mlx_test_stream();
    let root = std::env::var_os("QWEN4_PLE_FIXTURE")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_PLE_FIXTURE to a local checkpoint directory");
    let table_rows = 160_003_584_u64;
    let row_count = std::env::var("QWEN4_PLE_BENCH_ROWS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(512)
        .clamp(1, 4096);
    let mut state = 0x9e37_79b9_u64;
    let row_ids = (0..row_count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % table_rows
        })
        .collect::<Vec<_>>();

    fn lookup_ns(table: &PleMmapTable, row_ids: &[u64]) -> u128 {
        let start = Instant::now();
        let rows = table
            .lookup(row_ids, Device::Cpu)
            .expect("lookup benchmark rows");
        rows.eval().expect("evaluate benchmark rows");
        let _materialized = rows.to_bytes().expect("materialize benchmark rows");
        start.elapsed().as_nanos()
    }

    fn percentile(samples: &[u128], numerator: usize) -> u128 {
        let mut ordered = samples.to_vec();
        ordered.sort_unstable();
        let index = ((ordered.len() * numerator).div_ceil(100))
            .saturating_sub(1)
            .min(ordered.len() - 1);
        ordered[index]
    }

    let cached = PleMmapTable::open(
        &root,
        "language_model.model.layers.1",
        row_count,
        Some(table_rows),
        Some(128),
    )
    .expect("map real PLE table with bounded row cache");
    let cold_cached_ns = lookup_ns(&cached, &row_ids);
    let uncached = PleMmapTable::open(
        &root,
        "language_model.model.layers.1",
        0,
        Some(table_rows),
        Some(128),
    )
    .expect("map real PLE table without row cache");

    // Warm both the bounded row cache and host page cache before comparing
    // steady-state lookups; alternate order to reduce systematic bias.
    let _ = lookup_ns(&cached, &row_ids);
    let _ = lookup_ns(&uncached, &row_ids);
    let mut cached_ns = Vec::with_capacity(11);
    let mut uncached_ns = Vec::with_capacity(11);
    for sample in 0..11 {
        if sample % 2 == 0 {
            cached_ns.push(lookup_ns(&cached, &row_ids));
            uncached_ns.push(lookup_ns(&uncached, &row_ids));
        } else {
            uncached_ns.push(lookup_ns(&uncached, &row_ids));
            cached_ns.push(lookup_ns(&cached, &row_ids));
        }
    }
    let cached_stats = cached.stats().expect("cached lookup stats");
    let uncached_stats = uncached.stats().expect("uncached lookup stats");

    eprintln!(
        "PLE rows={row_count} row_payload_bytes=72 cold_cached_ms={:.3} warm_cached_p50_us={:.3} warm_cached_p95_us={:.3} warm_uncached_p50_us={:.3} warm_uncached_p95_us={:.3} cache_stats={cached_stats:?} uncached_stats={uncached_stats:?}",
        cold_cached_ns as f64 / 1_000_000.0,
        percentile(&cached_ns, 50) as f64 / 1_000.0,
        percentile(&cached_ns, 95) as f64 / 1_000.0,
        percentile(&uncached_ns, 50) as f64 / 1_000.0,
        percentile(&uncached_ns, 95) as f64 / 1_000.0,
    );
}
