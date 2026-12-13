//! Read Qwen4-Exp PLE affine-quantized embeddings directly from safetensors.
//!
//! The logical PLE table is split into many row shards. This loader retains
//! read-only file mappings and materializes only requested rows, with a bounded
//! row cache. It deliberately supports the checkpoint's MLX affine Q4 layout;
//! it does not load Basalt formats or silently reinterpret other codecs.

#![allow(
    clippy::indexing_slicing,
    reason = "safetensors tensor ranks and row dimensions are validated during storage construction"
)]
#![allow(
    dead_code,
    reason = "experimental storage counters are not yet exposed in the public serving metrics"
)]
#![allow(
    clippy::too_many_lines,
    reason = "opening a PLE table is one validation transaction over its shard map and tensor headers"
)]

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rmlx_core::error::{Error, Result};
use rmlx_loader::{load_shard_index, ShardHandle};
use rmlx_mlx::{dequantize, Array, Device, Dtype};
use safetensors::Dtype as SafeDtype;

const PLE_MARKER: &str = ".ple.ple_embedding.ngram_embedding.shards.";
const ROW_COMPONENTS: [&str; 3] = ["weight", "scales", "biases"];

#[derive(Debug, Clone)]
struct TensorRange {
    offset: usize,
    row_bytes: usize,
    rows: usize,
    dtype: SafeDtype,
}

#[derive(Debug, Clone)]
struct PLEShard {
    row_start: u64,
    row_count: u64,
    filename: String,
    ranges: [TensorRange; 3],
}

/// Resolve a logical row to its contiguous, sorted backing shard in O(log N).
/// `open` validates that shard starts are contiguous and ordered.
fn shard_index_for_row(shards: &[PLEShard], row_id: u64) -> Option<usize> {
    let index =
        shards.partition_point(|shard| shard.row_start.saturating_add(shard.row_count) <= row_id);
    shards.get(index).and_then(|shard| {
        (row_id >= shard.row_start && row_id < shard.row_start.saturating_add(shard.row_count))
            .then_some(index)
    })
}

#[derive(Debug, Clone)]
struct QuantizedRow {
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
}

#[derive(Debug, Clone)]
struct CachedRow {
    row: Arc<QuantizedRow>,
    older: Option<u64>,
    newer: Option<u64>,
}

#[derive(Debug, Default)]
struct CacheState {
    rows: HashMap<u64, CachedRow>,
    oldest: Option<u64>,
    newest: Option<u64>,
    hits: u64,
    misses: u64,
    bytes_read: u64,
}

impl CacheState {
    /// Move a present row to the newest end of the LRU list in O(1).
    fn touch(&mut self, row_id: u64) {
        if self.newest == Some(row_id) {
            return;
        }
        let Some((older, newer)) = self
            .rows
            .get(&row_id)
            .map(|entry| (entry.older, entry.newer))
        else {
            return;
        };
        if let Some(older_id) = older {
            if let Some(entry) = self.rows.get_mut(&older_id) {
                entry.newer = newer;
            }
        } else {
            self.oldest = newer;
        }
        if let Some(newer_id) = newer {
            if let Some(entry) = self.rows.get_mut(&newer_id) {
                entry.older = older;
            }
        } else {
            self.newest = older;
        }
        self.link_as_newest(row_id);
    }

    fn insert_newest(&mut self, row_id: u64, row: Arc<QuantizedRow>) {
        self.rows.insert(
            row_id,
            CachedRow {
                row,
                older: None,
                newer: None,
            },
        );
        self.link_as_newest(row_id);
    }

    fn link_as_newest(&mut self, row_id: u64) {
        let previous = self.newest;
        if let Some(previous_id) = previous {
            if let Some(entry) = self.rows.get_mut(&previous_id) {
                entry.newer = Some(row_id);
            }
        } else {
            self.oldest = Some(row_id);
        }
        if let Some(entry) = self.rows.get_mut(&row_id) {
            entry.older = previous;
            entry.newer = None;
        }
        self.newest = Some(row_id);
    }

    fn evict_oldest(&mut self) {
        let Some(row_id) = self.oldest else {
            return;
        };
        let Some(removed) = self.rows.remove(&row_id) else {
            self.oldest = None;
            self.newest = None;
            return;
        };
        self.oldest = removed.newer;
        if let Some(next_id) = removed.newer {
            if let Some(entry) = self.rows.get_mut(&next_id) {
                entry.older = None;
            }
        } else {
            self.newest = None;
        }
    }
}

/// Statistics for the bounded row cache and backing-file reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PleStorageStats {
    /// Calls to `lookup`, including empty calls.
    pub(super) lookups: u64,
    /// Total row IDs requested, including duplicates within/across calls.
    pub(super) rows: u64,
    /// Reads served from the in-memory row cache.
    pub(super) cache_hits: u64,
    /// Rows fetched from the mapped safetensors payload.
    pub(super) cache_misses: u64,
    /// Bytes copied from mapped tensor payloads.
    pub(super) bytes_read: u64,
}

/// Bounded out-of-core PLE table over a Qwen4 affine-Q4 checkpoint.
#[allow(missing_debug_implementations)]
pub(super) struct PleMmapTable {
    shards: Vec<PLEShard>,
    mappings: BTreeMap<String, ShardHandle>,
    row_count: u64,
    row_width: usize,
    group_size: usize,
    cache_rows: usize,
    lookup_calls: AtomicU64,
    rows_requested: AtomicU64,
    state: Mutex<CacheState>,
}

impl PleMmapTable {
    /// Map the tensors under `tensor_prefix` and retain at most `cache_rows`
    /// dequantized-source rows as packed affine Q4 tuples.
    pub(super) fn open(
        model_dir: &Path,
        tensor_prefix: &str,
        cache_rows: usize,
        expected_rows: Option<u64>,
        expected_row_width: Option<usize>,
    ) -> Result<Self> {
        if tensor_prefix.is_empty() {
            return Err(Error::Config(
                "Qwen4 PLE requires a non-empty tensor prefix".into(),
            ));
        }
        let index = load_shard_index(model_dir)?;
        let mut logical: BTreeMap<usize, BTreeMap<String, (String, String)>> = BTreeMap::new();
        for (name, filename) in &index.weight_map {
            let Some((prefix, suffix)) = name.split_once(PLE_MARKER) else {
                continue;
            };
            if !prefix.ends_with(tensor_prefix) && prefix != tensor_prefix.trim_end_matches('.') {
                continue;
            }
            let Some((id, component)) = suffix.split_once('.') else {
                continue;
            };
            let id = id.parse::<usize>().map_err(|_| {
                Error::Loader(format!("invalid Qwen4 PLE shard ID in tensor {name}"))
            })?;
            if !ROW_COMPONENTS.contains(&component) {
                return Err(Error::Loader(format!(
                    "unsupported Qwen4 PLE tensor component {component:?}"
                )));
            }
            if logical
                .entry(id)
                .or_default()
                .insert(component.to_owned(), (filename.clone(), name.clone()))
                .is_some()
            {
                return Err(Error::Loader(format!(
                    "duplicate Qwen4 PLE tensor component in {name}"
                )));
            }
        }
        if logical.is_empty() {
            return Err(Error::Loader(format!(
                "no Qwen4 PLE embedding tensors found for prefix {tensor_prefix:?}"
            )));
        }
        let mut mappings = BTreeMap::new();
        for components in logical.values() {
            for (filename, _) in components.values() {
                if !mappings.contains_key(filename) {
                    mappings.insert(filename.clone(), ShardHandle::open(model_dir, filename)?);
                }
            }
        }

        let mut shards = Vec::with_capacity(logical.len());
        let mut row_start = 0_u64;
        let mut expected_width = expected_row_width;
        let mut common_rows = None;
        for (expected_id, (id, components)) in logical.into_iter().enumerate() {
            if id != expected_id {
                return Err(Error::Loader(format!(
                    "Qwen4 PLE logical shards are not contiguous: expected {expected_id}, found {id}"
                )));
            }
            let mut ranges = Vec::with_capacity(3);
            let mut source_file = None::<String>;
            let mut row_count = None::<usize>;
            for component in ROW_COMPONENTS {
                let (filename, name) = components.get(component).ok_or_else(|| {
                    Error::Loader(format!("Qwen4 PLE shard {id} is missing {component}"))
                })?;
                let handle = mappings.get(filename).ok_or_else(|| {
                    Error::Loader(format!("Qwen4 PLE source shard {filename} was not mapped"))
                })?;
                let tensors = handle.safetensors()?;
                let tensor = tensors.tensor(name).map_err(|e| {
                    Error::Loader(format!("cannot read Qwen4 PLE tensor {name}: {e}"))
                })?;
                if tensor.shape().len() != 2 {
                    return Err(Error::Loader(format!(
                        "Qwen4 PLE tensor {name} must be rank 2, got {:?}",
                        tensor.shape()
                    )));
                }
                let rows = tensor.shape()[0];
                if rows == 0 || row_count.is_some_and(|previous| previous != rows) {
                    return Err(Error::Loader(format!(
                        "Qwen4 PLE shard {id} has inconsistent row counts"
                    )));
                }
                row_count = Some(rows);
                if source_file.as_ref().is_some_and(|file| file != filename) {
                    return Err(Error::Loader(format!(
                        "Qwen4 PLE shard {id} components span multiple files"
                    )));
                }
                source_file = Some(filename.clone());
                let dtype_ok = match component {
                    "weight" => tensor.dtype() == SafeDtype::U32,
                    "scales" | "biases" => tensor.dtype() == SafeDtype::BF16,
                    _ => false,
                };
                if !dtype_ok {
                    return Err(Error::Loader(format!(
                        "Qwen4 PLE {component} tensor {name} has unexpected dtype {:?}",
                        tensor.dtype()
                    )));
                }
                let columns = tensor.shape()[1];
                if columns == 0 {
                    return Err(Error::Loader(format!(
                        "Qwen4 PLE tensor {name} has zero columns"
                    )));
                }
                match component {
                    "weight" => {
                        let width = columns
                            .checked_mul(8)
                            .ok_or_else(|| Error::Loader("Qwen4 PLE row width overflow".into()))?;
                        if expected_width.is_some_and(|expected| expected != width) {
                            return Err(Error::Loader(format!(
                                "Qwen4 PLE row width {width} disagrees with expected {expected_width:?}"
                            )));
                        }
                        expected_width = Some(width);
                    }
                    "scales" | "biases" => {
                        if let Some(width) = expected_width {
                            if width % columns != 0 {
                                return Err(Error::Loader(format!(
                                    "Qwen4 PLE {component} groups do not divide row width"
                                )));
                            }
                            if width / columns != 64 {
                                return Err(Error::Loader(format!(
                                    "Qwen4 affine Q4 PLE expects group size 64, found {}",
                                    width / columns
                                )));
                            }
                        }
                    }
                    _ => {
                        return Err(Error::Loader(format!(
                            "unsupported Qwen4 PLE tensor component {component:?}"
                        )))
                    }
                }
                let full_file = handle.as_bytes();
                let tensor_bytes = tensor.data();
                let offset = (tensor_bytes.as_ptr() as usize)
                    .checked_sub(full_file.as_ptr() as usize)
                    .ok_or_else(|| Error::Loader("invalid Qwen4 PLE mmap tensor offset".into()))?;
                let row_bytes = tensor_bytes
                    .len()
                    .checked_div(rows)
                    .filter(|bytes| bytes.saturating_mul(rows) == tensor_bytes.len())
                    .ok_or_else(|| Error::Loader(format!("invalid row stride for {name}")))?;
                ranges.push(TensorRange {
                    offset,
                    row_bytes,
                    rows,
                    dtype: tensor.dtype(),
                });
            }
            let row_count = row_count
                .ok_or_else(|| Error::Loader(format!("Qwen4 PLE shard {id} has no tensors")))?;
            if common_rows.is_some_and(|previous| previous != row_count) {
                return Err(Error::Loader(
                    "Qwen4 PLE logical shards have inconsistent row counts".into(),
                ));
            }
            common_rows = Some(row_count);
            let range_array: [TensorRange; 3] = ranges.try_into().map_err(|_| {
                Error::Loader(format!(
                    "Qwen4 PLE shard {id} must have three quant tensors"
                ))
            })?;
            shards.push(PLEShard {
                row_start,
                row_count: row_count as u64,
                filename: source_file.unwrap_or_default(),
                ranges: range_array,
            });
            row_start = row_start
                .checked_add(row_count as u64)
                .ok_or_else(|| Error::Loader("Qwen4 PLE total row count overflow".into()))?;
        }
        let row_width = expected_width
            .ok_or_else(|| Error::Loader("Qwen4 PLE row width could not be determined".into()))?;
        if row_width % 64 != 0 {
            return Err(Error::Loader(format!(
                "Qwen4 affine Q4 PLE row width {row_width} is not divisible by group size 64"
            )));
        }
        if expected_rows.is_some_and(|expected| expected != row_start) {
            return Err(Error::Loader(format!(
                "Qwen4 PLE row count {row_start} disagrees with expected {expected_rows:?}"
            )));
        }
        Ok(Self {
            shards,
            mappings,
            row_count: row_start,
            row_width,
            group_size: 64,
            cache_rows,
            lookup_calls: AtomicU64::new(0),
            rows_requested: AtomicU64::new(0),
            state: Mutex::new(CacheState::default()),
        })
    }

    /// Total logical PLE rows.
    pub(super) fn row_count(&self) -> u64 {
        self.row_count
    }

    /// Width of each dequantized embedding row.
    pub(super) fn row_width(&self) -> usize {
        self.row_width
    }

    /// Resolve hashed PLE row IDs shaped `[batch][sequence][head]` and return
    /// the concatenated per-head embedding `[batch, sequence, heads * row_width]`.
    /// This is the out-of-core counterpart of the reference sharded embedding
    /// lookup; flattened row order is preserved exactly.
    pub(super) fn lookup_token_rows(
        &self,
        token_rows: &[Vec<Vec<u64>>],
        device: Device,
    ) -> Result<Array> {
        let batch = token_rows.len();
        let sequence = token_rows.first().map_or(0, Vec::len);
        let heads = token_rows
            .first()
            .and_then(|row| row.first())
            .map_or(0, Vec::len);
        if batch == 0
            || sequence == 0
            || heads == 0
            || token_rows
                .iter()
                .any(|row| row.len() != sequence || row.iter().any(|token| token.len() != heads))
        {
            return Err(Error::Model(
                "Qwen4 PLE row IDs must be dense [batch, sequence, heads]".into(),
            ));
        }
        let row_ids = token_rows
            .iter()
            .flat_map(|sequence_rows| sequence_rows.iter())
            .flat_map(|head_rows| head_rows.iter().copied())
            .collect::<Vec<_>>();
        let embeddings = self.lookup(&row_ids, device)?;
        let output_width = heads
            .checked_mul(self.row_width)
            .ok_or_else(|| Error::Model("Qwen4 PLE output width overflow".into()))?;
        let shape = [
            i32::try_from(batch).map_err(|_| Error::Model("Qwen4 PLE batch exceeds i32".into()))?,
            i32::try_from(sequence)
                .map_err(|_| Error::Model("Qwen4 PLE sequence exceeds i32".into()))?,
            i32::try_from(output_width)
                .map_err(|_| Error::Model("Qwen4 PLE output width exceeds i32".into()))?,
        ];
        embeddings.reshape(&shape, device)
    }

    /// Read selected rows and return dense embeddings on `device`.
    pub(super) fn lookup(&self, row_ids: &[u64], device: Device) -> Result<Array> {
        self.lookup_calls.fetch_add(1, Ordering::Relaxed);
        self.rows_requested
            .fetch_add(row_ids.len() as u64, Ordering::Relaxed);
        if row_ids.is_empty() {
            return Array::from_bytes(&[], &[0, self.row_width as i32], Dtype::Bf16);
        }
        let mut rows = Vec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            if row_id >= self.row_count {
                return Err(Error::Model(format!(
                    "Qwen4 PLE row {row_id} is outside table length {}",
                    self.row_count
                )));
            }
            rows.push(self.read_row(row_id)?);
        }
        let mut weight_bytes = Vec::new();
        let mut scale_bytes = Vec::new();
        let mut bias_bytes = Vec::new();
        for row in rows {
            weight_bytes.extend_from_slice(&row.weight);
            scale_bytes.extend_from_slice(&row.scales);
            bias_bytes.extend_from_slice(&row.biases);
        }
        let n = i32::try_from(row_ids.len())
            .map_err(|_| Error::Model("Qwen4 PLE lookup batch exceeds i32".into()))?;
        let packed_width = i32::try_from(self.row_width / 8)
            .map_err(|_| Error::Model("Qwen4 PLE packed width exceeds i32".into()))?;
        let groups = i32::try_from(self.row_width / self.group_size)
            .map_err(|_| Error::Model("Qwen4 PLE group count exceeds i32".into()))?;
        let weight = Array::from_bytes(&weight_bytes, &[n, packed_width], Dtype::U32)?;
        let scales = Array::from_bytes(&scale_bytes, &[n, groups], Dtype::Bf16)?;
        let biases = Array::from_bytes(&bias_bytes, &[n, groups], Dtype::Bf16)?;
        dequantize(
            &weight,
            &scales,
            Some(&biases),
            i32::try_from(self.group_size)
                .map_err(|_| Error::Model("Qwen4 PLE group size exceeds i32".into()))?,
            4,
            "affine",
            device,
        )
    }

    /// Lookup counters. This is observability for experiments, not a policy
    /// knob: the storage remains bounded by `cache_rows` configured at load.
    pub(super) fn stats(&self) -> Result<PleStorageStats> {
        let state = self
            .state
            .lock()
            .map_err(|_| Error::Model("Qwen4 PLE row-cache mutex poisoned".into()))?;
        Ok(PleStorageStats {
            lookups: self.lookup_calls.load(Ordering::Relaxed),
            rows: self.rows_requested.load(Ordering::Relaxed),
            cache_hits: state.hits,
            cache_misses: state.misses,
            bytes_read: state.bytes_read,
        })
    }

    fn read_row(&self, row_id: u64) -> Result<Arc<QuantizedRow>> {
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| Error::Model("Qwen4 PLE row-cache mutex poisoned".into()))?;
            if let Some(row) = state.rows.get(&row_id).map(|entry| Arc::clone(&entry.row)) {
                state.hits += 1;
                state.touch(row_id);
                return Ok(row);
            }
        }
        let shard_index = shard_index_for_row(&self.shards, row_id)
            .ok_or_else(|| Error::Loader(format!("Qwen4 PLE row {row_id} has no backing shard")))?;
        let shard = &self.shards[shard_index];
        let row_offset = usize::try_from(row_id - shard.row_start)
            .map_err(|_| Error::Loader("Qwen4 PLE row offset exceeds usize".into()))?;
        let file = self.mappings.get(&shard.filename).ok_or_else(|| {
            Error::Loader(format!(
                "Qwen4 PLE backing file {} is not mapped",
                shard.filename
            ))
        })?;
        let mut pieces = Vec::with_capacity(3);
        for range in &shard.ranges {
            if row_offset >= range.rows {
                return Err(Error::Loader("Qwen4 PLE row exceeds tensor shard".into()));
            }
            let start =
                range
                    .offset
                    .checked_add(row_offset.checked_mul(range.row_bytes).ok_or_else(|| {
                        Error::Loader("Qwen4 PLE row-byte offset overflow".into())
                    })?)
                    .ok_or_else(|| Error::Loader("Qwen4 PLE row offset overflow".into()))?;
            let end = start
                .checked_add(range.row_bytes)
                .ok_or_else(|| Error::Loader("Qwen4 PLE row end overflow".into()))?;
            let bytes = file
                .as_bytes()
                .get(start..end)
                .ok_or_else(|| Error::Loader("Qwen4 PLE row range exceeds mapped shard".into()))?;
            pieces.push(bytes.to_vec());
        }
        let row = Arc::new(QuantizedRow {
            weight: pieces.remove(0),
            scales: pieces.remove(0),
            biases: pieces.remove(0),
        });
        let row_bytes = row.weight.len() + row.scales.len() + row.biases.len();
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Model("Qwen4 PLE row-cache mutex poisoned".into()))?;
        state.misses += 1;
        state.bytes_read = state.bytes_read.saturating_add(row_bytes as u64);
        if self.cache_rows > 0 {
            // Another request may have populated this row while the mmap read
            // was in flight. Do not insert the same key twice into the linked
            // LRU structure; retain the already cached bytes and refresh it.
            if let Some(existing) = state.rows.get(&row_id).map(|entry| Arc::clone(&entry.row)) {
                state.touch(row_id);
                return Ok(existing);
            }
            state.insert_newest(row_id, Arc::clone(&row));
            while state.rows.len() > self.cache_rows {
                state.evict_oldest();
            }
        }
        Ok(row)
    }
}

#[cfg(test)]
mod shard_lookup_tests {
    use super::{shard_index_for_row, PLEShard, TensorRange};
    use safetensors::Dtype;

    fn shard(row_start: u64, row_count: u64) -> PLEShard {
        let range = TensorRange {
            offset: 0,
            row_bytes: 1,
            rows: row_count as usize,
            dtype: Dtype::U32,
        };
        PLEShard {
            row_start,
            row_count,
            filename: String::new(),
            ranges: [range.clone(), range.clone(), range],
        }
    }

    #[test]
    fn binary_lookup_selects_shard_boundaries_and_rejects_past_end() {
        let shards = [shard(0, 10), shard(10, 10), shard(20, 10)];
        assert_eq!(shard_index_for_row(&shards, 0), Some(0));
        assert_eq!(shard_index_for_row(&shards, 9), Some(0));
        assert_eq!(shard_index_for_row(&shards, 10), Some(1));
        assert_eq!(shard_index_for_row(&shards, 19), Some(1));
        assert_eq!(shard_index_for_row(&shards, 20), Some(2));
        assert_eq!(shard_index_for_row(&shards, 29), Some(2));
        assert_eq!(shard_index_for_row(&shards, 30), None);
    }
}

impl PLEShard {
    #[allow(
        dead_code,
        reason = "range metadata validated and retained for diagnostics"
    )]
    fn _dtype_triplet(&self) -> [SafeDtype; 3] {
        [
            self.ranges[0].dtype,
            self.ranges[1].dtype,
            self.ranges[2].dtype,
        ]
    }
}
