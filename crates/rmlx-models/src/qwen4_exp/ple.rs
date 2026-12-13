//! Qwen4-Exp PLE n-gram hashing and row layout.
//!
//! This is the architecture-level portion of the PLE path. Storage is kept
//! separate so the same row IDs can be served from resident or out-of-core
//! embeddings without changing model semantics.

use rmlx_core::error::{Error, Result};

use super::config::Qwen4ExpConfig;

const MASK64: u64 = u64::MAX;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

/// Row vocabulary sizes and offsets for each PLE n-gram head.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHeadLayout {
    /// Prime modulus for each head.
    pub vocab_sizes: Vec<u64>,
    /// Starting row for each head in the combined table.
    pub offsets: Vec<u64>,
    /// Number of rows used by all heads before padding.
    pub rows: u64,
}

/// PLE row-ID generator matching Qwen4-Exp's EOS-aware hash contract.
#[derive(Debug, Clone)]
pub struct PleHasher {
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    multipliers: Vec<u64>,
    layout: PleHeadLayout,
}

impl PleHasher {
    /// Build a PLE hasher for one PLE layer (0-based PLE layer ordinal).
    pub fn new(config: &Qwen4ExpConfig, ple_layer_index: usize) -> Result<Self> {
        if config.ngram_size < 2 || config.heads_per_ngram == 0 {
            return Err(Error::Config(
                "qwen4_exp PLE: ngram_size must be >= 2 and heads_per_ngram > 0".into(),
            ));
        }
        let eos_token_id = *config.eos_token_ids.first().ok_or_else(|| {
            Error::Config(
                "qwen4_exp PLE: an EOS token is required for segment-aware hashing".into(),
            )
        })?;
        let total_heads = (config.ngram_size - 1)
            .checked_mul(config.heads_per_ngram)
            .ok_or_else(|| Error::Config("qwen4_exp PLE: head count overflow".into()))?;
        let first_global_head = ple_layer_index
            .checked_mul(total_heads)
            .ok_or_else(|| Error::Config("qwen4_exp PLE: global head index overflow".into()))?;
        let mut vocab_sizes = Vec::with_capacity(total_heads);
        let mut offsets = Vec::with_capacity(total_heads);
        let mut rows = 0_u64;
        for head in 0..total_heads {
            let nth = first_global_head
                .checked_add(head)
                .and_then(|n| n.checked_add(1))
                .ok_or_else(|| Error::Config("qwen4_exp PLE: prime index overflow".into()))?;
            let base = u64::try_from(config.ngram_vocab_size_base)
                .map_err(|_| Error::Config("qwen4_exp PLE: base vocabulary overflow".into()))?;
            let size = nth_prime_after(base.saturating_sub(1), nth)?;
            offsets.push(rows);
            rows = rows
                .checked_add(size)
                .ok_or_else(|| Error::Config("qwen4_exp PLE: table row count overflow".into()))?;
            vocab_sizes.push(size);
        }
        let base_seed = config
            .seed
            .wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
        let multiplier_max = i64::MAX as u64 / (config.vocab_size.max(1) as u64);
        let half_bound = (multiplier_max / 2).max(1);
        let multipliers = (0..config.ngram_size)
            .map(|i| {
                let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((i + 1) as u64));
                2 * (splitmix64(value) % half_bound) + 1
            })
            .collect();
        Ok(Self {
            ngram_size: config.ngram_size,
            heads_per_ngram: config.heads_per_ngram,
            eos_token_id,
            multipliers,
            layout: PleHeadLayout {
                vocab_sizes,
                offsets,
                rows,
            },
        })
    }

    /// Initial per-sequence rolling history: virtual EOS tokens before the
    /// first request token.
    pub(super) fn initial_history(&self, batch_size: usize) -> Vec<Vec<u32>> {
        vec![vec![self.eos_token_id; self.ngram_size - 1]; batch_size]
    }

    /// Padded row count expected by a sharded PLE embedding table.
    pub fn padded_rows(&self, divisible_by: usize) -> Result<u64> {
        if divisible_by == 0 {
            return Err(Error::Config(
                "qwen4_exp PLE: padding divisor must be positive".into(),
            ));
        }
        let d = divisible_by as u64;
        self.layout
            .rows
            .checked_add(d - 1)
            .map(|n| n / d * d)
            .ok_or_else(|| Error::Config("qwen4_exp PLE: padded row count overflow".into()))
    }

    /// Return combined table row IDs for a batch of token sequences.
    ///
    /// Each sequence starts with virtual EOS context. After an EOS token, all
    /// shifted n-gram sources are reset at that boundary, matching the model's
    /// `_shift_right_ignore_eos` behavior. Output is `[batch][seq][heads]`.
    pub fn row_ids(&self, batch_tokens: &[Vec<u32>]) -> Result<Vec<Vec<Vec<u64>>>> {
        let mut history = batch_tokens
            .iter()
            .map(|_| vec![self.eos_token_id; self.ngram_size - 1])
            .collect::<Vec<_>>();
        self.row_ids_with_history(batch_tokens, &mut history)
    }

    /// Hash a token chunk and advance each sequence's rolling n-gram history.
    ///
    /// The history must contain exactly `ngram_size - 1` preceding tokens for
    /// every batch row. Keep this state per request/PLE layer; using a shared
    /// history across agents would leak context and produce different table
    /// rows. Updates happen only after the chunk's input geometry is validated.
    #[allow(
        clippy::indexing_slicing,
        reason = "history length and batch geometry are validated before per-token fixed-rank access"
    )]
    pub fn row_ids_with_history(
        &self,
        batch_tokens: &[Vec<u32>],
        history: &mut [Vec<u32>],
    ) -> Result<Vec<Vec<Vec<u64>>>> {
        let expected_history = self.ngram_size - 1;
        if batch_tokens.len() != history.len()
            || history.iter().any(|row| row.len() != expected_history)
        {
            return Err(Error::Model(format!(
                "Qwen4 PLE rolling history mismatch: batch {}, history {}, required tokens per row {expected_history}",
                batch_tokens.len(), history.len()
            )));
        }
        let heads = expected_history * self.heads_per_ngram;
        batch_tokens
            .iter()
            .zip(history.iter_mut())
            .map(|(tokens, history)| {
                let mut sequence = Vec::with_capacity(tokens.len());
                for &token in tokens {
                    history.push(token);
                    let mut token_rows = Vec::with_capacity(heads);
                    let mut head = 0;
                    for ngram in 2..=self.ngram_size {
                        for _ in 0..self.heads_per_ngram {
                            let mut mixed = u64::from(history[history.len() - 1])
                                .wrapping_mul(self.multipliers[0]);
                            for position in 1..ngram {
                                mixed ^= u64::from(history[history.len() - 1 - position])
                                    .wrapping_mul(self.multipliers[position]);
                            }
                            let row =
                                self.layout.offsets[head] + mixed % self.layout.vocab_sizes[head];
                            token_rows.push(row);
                            head += 1;
                        }
                    }
                    sequence.push(token_rows);
                    if token == self.eos_token_id {
                        *history = vec![self.eos_token_id; expected_history];
                    } else if history.len() > expected_history {
                        history.drain(..history.len() - expected_history);
                    }
                }
                Ok(sequence)
            })
            .collect()
    }

    /// The per-head prime table layout.
    pub fn layout(&self) -> &PleHeadLayout {
        &self.layout
    }
}

fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(SPLITMIX_GAMMA) & MASK64;
    z = ((z ^ (z >> 30)).wrapping_mul(SPLITMIX_M1)) & MASK64;
    z = ((z ^ (z >> 27)).wrapping_mul(SPLITMIX_M2)) & MASK64;
    z ^ (z >> 31)
}

fn nth_prime_after(start: u64, count: usize) -> Result<u64> {
    let mut candidate = start;
    for _ in 0..count {
        candidate = candidate
            .checked_add(1)
            .ok_or_else(|| Error::Config("qwen4_exp PLE: prime search overflow".into()))?;
        while !is_prime(candidate) {
            candidate = candidate
                .checked_add(1)
                .ok_or_else(|| Error::Config("qwen4_exp PLE: prime search overflow".into()))?;
        }
    }
    Ok(candidate)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3_u64;
    while divisor <= value / divisor {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}
