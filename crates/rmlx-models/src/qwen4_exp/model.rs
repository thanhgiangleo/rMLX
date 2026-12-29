//! Native Qwen4-Exp text model with fresh-sequence and incremental paths.

use std::sync::atomic::{AtomicU64, Ordering};

use rmlx_core::error::{Error, Result};
use rmlx_kv_quant::KvQuant;
use rmlx_mlx::{broadcast_to, concatenate, Array, Device};

use crate::{
    layers::{Embedding, Linear},
    qwen4_exp::{
        config::Qwen4ExpConfig,
        decoder::{Qwen4DecoderLayer, Qwen4DecoderState},
        hyper_connection::HyperConnection,
    },
};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Qwen4-Exp text model loaded from an MLX checkpoint.
#[allow(missing_debug_implementations)]
pub struct Qwen4ExpText {
    /// Parsed architecture and quantization configuration.
    pub cfg: Qwen4ExpConfig,
    embed_tokens: Embedding,
    layers: Vec<Qwen4DecoderLayer>,
    final_hc: HyperConnection,
    lm_head: Option<Linear>,
    cache_identity: u64,
    pub(crate) kv_bytes: crate::kv_bytes::KvBytesCounter,
}

impl Qwen4ExpText {
    pub(super) fn from_parts(
        cfg: Qwen4ExpConfig,
        embed_tokens: Embedding,
        layers: Vec<Qwen4DecoderLayer>,
        final_hc: HyperConnection,
        lm_head: Option<Linear>,
    ) -> Self {
        Self {
            cfg,
            embed_tokens,
            layers,
            final_hc,
            lm_head,
            cache_identity: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            kv_bytes: crate::kv_bytes::KvBytesCounter::default(),
        }
    }

    /// Allocate isolated incremental state for this model instance.
    pub fn new_cache(&self, kv_quant: KvQuant) -> Result<Qwen4ExpCache> {
        let max_seq = if self.cfg.max_position_embeddings == 0 {
            rmlx_kv_quant::KV_MAX_SEQ_DEFAULT
        } else {
            i32::try_from(self.cfg.max_position_embeddings)
                .map_err(|_| Error::Config("Qwen4 max_position_embeddings exceeds i32".into()))?
        };
        self.new_cache_with_max_seq(kv_quant, max_seq)
    }

    /// Allocate request state with an explicit maximum sequence length.
    ///
    /// `KvCache` grows lazily up to this ceiling; this does not reserve the full
    /// context up front. Callers should resolve and validate their per-request
    /// context policy before constructing the cache.
    pub fn new_cache_with_max_seq(&self, kv_quant: KvQuant, max_seq: i32) -> Result<Qwen4ExpCache> {
        if max_seq <= 0 {
            return Err(Error::Config("Qwen4 cache max_seq must be positive".into()));
        }
        let layers = self
            .layers
            .iter()
            .map(|layer| layer.new_request_state(kv_quant, 1, max_seq))
            .collect::<Result<Vec<_>>>()?;
        Ok(Qwen4ExpCache {
            model_identity: self.cache_identity,
            offset: 0,
            max_seq,
            in_prefill: false,
            poisoned: false,
            speculative_round: None,
            layers,
        })
    }

    /// Begin recording one verifier/draft round on the current request cache.
    ///
    /// Call this immediately before feeding the carry token and proposed tokens
    /// through cached forward. On full acceptance call
    /// `commit_speculative_round`; on rejection call
    /// `rollback_speculative_round` with the accepted prefix length. Nested
    /// rounds and rounds during prompt prefill are refused.
    pub fn begin_speculative_round(&self, cache: &mut Qwen4ExpCache) -> Result<()> {
        cache.validate_model(self.cache_identity)?;
        if cache.in_prefill || cache.speculative_round.is_some() {
            return Err(Error::Model(
                "Qwen4 speculative round requires an idle non-prefill cache".into(),
            ));
        }
        for (layer, state) in self.layers.iter().zip(&mut cache.layers) {
            if let Err(error) = layer.arm_speculative_round(state) {
                cache.poisoned = true;
                return Err(error);
            }
        }
        cache.speculative_round = Some(Qwen4SpeculativeRoundState {
            base_offset: cache.offset,
        });
        Ok(())
    }

    /// Commit all tokens forwarded since `begin_speculative_round`, releasing
    /// GDN and PLE tapes without changing the live state.
    pub fn commit_speculative_round(&self, cache: &mut Qwen4ExpCache) -> Result<()> {
        cache.validate_model(self.cache_identity)?;
        let Some(round) = cache.speculative_round.take() else {
            return Err(Error::Model("Qwen4 has no active speculative round".into()));
        };
        if cache.offset < round.base_offset {
            cache.poisoned = true;
            return Err(Error::Model(
                "Qwen4 speculative round offset moved before its starting prefix".into(),
            ));
        }
        for (layer, state) in self.layers.iter().zip(&mut cache.layers) {
            layer.commit_speculative_round(state);
        }
        Ok(())
    }

    /// Keep only the first `accepted_tokens` forwarded positions of the active
    /// speculative round. QSA KV/indexer state truncates in lockstep, GDN state
    /// is refolded from its recurrence tape, and PLE hash/convolution state
    /// is reconstructed from the PLE tape, including partial chunk rollback.
    /// A failure poisons the
    /// request cache; discard it rather than continuing with partially rolled
    /// back layer state.
    pub fn rollback_speculative_round(
        &self,
        cache: &mut Qwen4ExpCache,
        accepted_tokens: usize,
        device: Device,
    ) -> Result<()> {
        cache.validate_model(self.cache_identity)?;
        let Some(round) = cache.speculative_round.take() else {
            return Err(Error::Model("Qwen4 has no active speculative round".into()));
        };
        let Some(consumed) = cache.offset.checked_sub(round.base_offset) else {
            cache.speculative_round = Some(round);
            return Err(Error::Model(
                "Qwen4 speculative round offset is inconsistent".into(),
            ));
        };
        let round_len = usize::try_from(consumed)
            .map_err(|_| Error::Model("Qwen4 speculative round length is invalid".into()))?;
        if accepted_tokens > round_len {
            cache.speculative_round = Some(round);
            return Err(Error::Model(format!(
                "Qwen4 speculative rollback keeps {accepted_tokens} of {round_len} tokens"
            )));
        }
        let accepted_i32 = i32::try_from(accepted_tokens)
            .map_err(|_| Error::Model("Qwen4 accepted speculative length exceeds i32".into()))?;
        let target_offset = round
            .base_offset
            .checked_add(accepted_i32)
            .ok_or_else(|| Error::Model("Qwen4 speculative target offset overflow".into()))?;
        if accepted_tokens == round_len {
            for (layer, state) in self.layers.iter().zip(&mut cache.layers) {
                layer.commit_speculative_round(state);
            }
            return Ok(());
        }
        for (layer, state) in self.layers.iter().zip(&mut cache.layers) {
            if let Err(error) = layer.rollback_speculative_round(
                state,
                round_len,
                accepted_tokens,
                target_offset,
                device,
            ) {
                cache.poisoned = true;
                return Err(error);
            }
        }
        cache.offset = target_offset;
        Ok(())
    }

    /// Enter bulk-prefill mode on all QSA target KV caches.
    pub fn enter_prefill(&self, cache: &mut Qwen4ExpCache) -> Result<()> {
        cache.validate_model(self.cache_identity)?;
        if cache.in_prefill || cache.offset != 0 {
            return Err(Error::Model(
                "Qwen4 prefill can only start once on an empty request cache".into(),
            ));
        }
        for layer in &mut cache.layers {
            layer.enter_prefill();
        }
        cache.in_prefill = true;
        Ok(())
    }

    /// Flush lazy cache/state writes between prompt chunks without evaluating
    /// the logits head from non-final chunks.
    pub fn eval_prefill_state(&self, cache: &Qwen4ExpCache) -> Result<()> {
        cache.validate_model(self.cache_identity)?;
        for layer in &cache.layers {
            layer.eval_prefill_state()?;
        }
        Ok(())
    }

    /// Leave bulk-prefill mode on every QSA cache. All layers are attempted
    /// even if one fails, and any failure poisons the request cache.
    pub fn exit_prefill(&self, cache: &mut Qwen4ExpCache, device: Device) -> Result<()> {
        if cache.model_identity != self.cache_identity {
            return Err(Error::Model(
                "Qwen4 cache belongs to a different model instance".into(),
            ));
        }
        if !cache.in_prefill {
            return Err(Error::Model("Qwen4 cache is not in prefill mode".into()));
        }
        let mut first_error = None;
        for layer in &mut cache.layers {
            if let Err(error) = layer.exit_prefill(device) {
                first_error.get_or_insert(error);
            }
        }
        cache.in_prefill = false;
        if let Some(error) = first_error {
            cache.poisoned = true;
            return Err(error);
        }
        Ok(())
    }

    /// Cached chunk forward. If a layer fails after mutating recurrent state,
    /// this cache is poisoned and must be discarded rather than reused.
    pub fn forward_chunk(
        &self,
        ids: &[u32],
        cache: &mut Qwen4ExpCache,
        device: Device,
    ) -> Result<Array> {
        if cache.model_identity != self.cache_identity {
            return Err(Error::Model(
                "Qwen4 cache belongs to a different model instance".into(),
            ));
        }
        if cache.poisoned {
            return Err(Error::Model(
                "Qwen4 request cache was invalidated by an earlier failed forward".into(),
            ));
        }
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size) {
            return Err(Error::Model(
                "Qwen4 chunk requires non-empty in-vocabulary token IDs".into(),
            ));
        }
        let chunk_len = i32::try_from(ids.len())
            .map_err(|_| Error::Model("Qwen4 chunk exceeds i32 token count".into()))?;
        let next_offset = cache
            .offset
            .checked_add(chunk_len)
            .ok_or_else(|| Error::Model("Qwen4 cache offset overflow".into()))?;
        if next_offset > cache.max_seq {
            return Err(Error::Model(format!(
                "Qwen4 chunk would exceed cache context limit {} (current offset {}, chunk {})",
                cache.max_seq, cache.offset, chunk_len
            )));
        }
        let result = self.forward_chunk_inner(ids, cache, device, &[], false);
        match result {
            Ok((logits, _)) => {
                cache.offset = next_offset;
                Ok(logits)
            }
            Err(error) => {
                cache.poisoned = true;
                Err(error)
            }
        }
    }

    /// Cached verifier forward with Qwen4 reference-compatible hidden taps.
    /// The taps are the HC-mixed output after each requested layer and are
    /// returned for every input position as `[1, sequence, tap_count * hidden]`.
    /// Cache advances exactly once on success; a partial layer failure poisons
    /// it just like `forward_chunk`.
    pub fn forward_chunk_with_hidden_taps(
        &self,
        ids: &[u32],
        capture_layer_ids: &[usize],
        cache: &mut Qwen4ExpCache,
        device: Device,
    ) -> Result<(Array, Array)> {
        self.forward_chunk_with_capture_mode(ids, capture_layer_ids, cache, device, false)
    }

    /// Cached speculative-verifier forward returning logits for every fed
    /// position plus the requested Qwen4 HC-mixed layer taps. For a round that
    /// feeds `[carry, draft_0, ...]`, the logits are `[1, fed_len, vocab]` and
    /// taps are `[1, fed_len, tap_count * hidden_size]`.
    pub fn forward_chunk_verify_capture(
        &self,
        ids: &[u32],
        capture_layer_ids: &[usize],
        cache: &mut Qwen4ExpCache,
        device: Device,
    ) -> Result<(Array, Array)> {
        self.forward_chunk_with_capture_mode(ids, capture_layer_ids, cache, device, true)
    }

    fn forward_chunk_with_capture_mode(
        &self,
        ids: &[u32],
        capture_layer_ids: &[usize],
        cache: &mut Qwen4ExpCache,
        device: Device,
        all_logits: bool,
    ) -> Result<(Array, Array)> {
        if capture_layer_ids.is_empty()
            || capture_layer_ids
                .iter()
                .any(|&layer| layer >= self.layers.len())
            || capture_layer_ids.windows(2).any(|pair| {
                pair.first()
                    .zip(pair.get(1))
                    .is_some_and(|(left, right)| left >= right)
            })
        {
            return Err(Error::Config(
                "Qwen4 hidden taps must be non-empty, in-range, and strictly increasing".into(),
            ));
        }
        if cache.model_identity != self.cache_identity {
            return Err(Error::Model(
                "Qwen4 cache belongs to a different model instance".into(),
            ));
        }
        if cache.poisoned {
            return Err(Error::Model(
                "Qwen4 request cache was invalidated by an earlier failed forward".into(),
            ));
        }
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size) {
            return Err(Error::Model(
                "Qwen4 chunk requires non-empty in-vocabulary token IDs".into(),
            ));
        }
        let chunk_len = i32::try_from(ids.len())
            .map_err(|_| Error::Model("Qwen4 chunk exceeds i32 token count".into()))?;
        let next_offset = cache
            .offset
            .checked_add(chunk_len)
            .ok_or_else(|| Error::Model("Qwen4 cache offset overflow".into()))?;
        if next_offset > cache.max_seq {
            return Err(Error::Model(format!(
                "Qwen4 chunk would exceed cache context limit {} (current offset {}, chunk {})",
                cache.max_seq, cache.offset, chunk_len
            )));
        }
        match self.forward_chunk_inner(ids, cache, device, capture_layer_ids, all_logits) {
            Ok((logits, Some(taps))) => {
                cache.offset = next_offset;
                Ok((logits, taps))
            }
            Ok((_, None)) => {
                cache.poisoned = true;
                Err(Error::Model(
                    "Qwen4 hidden-tap forward produced no captures".into(),
                ))
            }
            Err(error) => {
                cache.poisoned = true;
                Err(error)
            }
        }
    }

    fn forward_chunk_inner(
        &self,
        ids: &[u32],
        cache: &mut Qwen4ExpCache,
        device: Device,
        capture_layer_ids: &[usize],
        all_logits: bool,
    ) -> Result<(Array, Option<Array>)> {
        let sequence = i32::try_from(ids.len())
            .map_err(|_| Error::Model("Qwen4 input sequence exceeds i32".into()))?;
        let ids_i32 = ids
            .iter()
            .map(|&id| {
                i32::try_from(id)
                    .map_err(|_| Error::Model("Qwen4 token ID exceeds i32 range".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let input_ids = Array::from_i32_slice(&ids_i32, &[sequence])?;
        let embedded = self.embed_tokens.forward(&input_ids, device)?;
        let embedded = embedded.reshape(&[1, sequence, self.cfg.hidden_size as i32], device)?;
        let stream_view = rmlx_mlx::expand_dims(&embedded, 2, device)?;
        let mut hidden = broadcast_to(
            &stream_view,
            &[
                1,
                sequence,
                self.cfg.hc_count as i32,
                self.cfg.hidden_size as i32,
            ],
            device,
        )?
        .reshape(
            &[
                1,
                sequence,
                (self.cfg.hc_count * self.cfg.hidden_size) as i32,
            ],
            device,
        )?;
        let tokens = vec![ids.to_vec()];
        let mut captured = Vec::with_capacity(capture_layer_ids.len());
        for (layer_idx, (layer, state)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            hidden = layer.forward_cached(
                &hidden,
                &tokens,
                state,
                cache.offset,
                self.cfg.hc_count,
                self.cfg.hidden_size,
                device,
            )?;
            if capture_layer_ids.binary_search(&layer_idx).is_ok() {
                let (tap, no_injection) = self.final_hc.forward(&hidden, device)?;
                if no_injection.is_some() {
                    return Err(Error::Model(
                        "Qwen4 captured hyper-connection unexpectedly injected a block".into(),
                    ));
                }
                captured.push(tap);
            }
        }
        let (hidden, no_injection) = self.final_hc.forward(&hidden, device)?;
        if no_injection.is_some() {
            return Err(Error::Model(
                "Qwen4 final hyper-connection must not inject a block".into(),
            ));
        }
        // Qwen4 has no final RMSNorm: the final hyper-connection mixer
        // normalizes each stream before combining them, then the LM head reads
        // the merged hidden state directly (matching mlx_lm's Qwen4ExpModel).
        let logits = match &self.lm_head {
            Some(head) => head.forward(&hidden, device)?,
            None => self.embed_tokens.as_linear(&hidden, device)?,
        };
        let logits = if all_logits {
            logits.slice(
                &[0, 0, 0],
                &[1, sequence, self.cfg.vocab_size as i32],
                &[1, 1, 1],
                device,
            )?
        } else {
            logits.slice(
                &[0, sequence - 1, 0],
                &[1, sequence, self.cfg.vocab_size as i32],
                &[1, 1, 1],
                device,
            )?
        };
        let taps = if captured.is_empty() {
            None
        } else {
            let refs: Vec<&Array> = captured.iter().collect();
            Some(concatenate(&refs, 2, device)?)
        };
        Ok((logits, taps))
    }

    /// Decode one materialized token Array from the shared pipelined loop.
    ///
    /// Qwen4 PLE consumes token IDs as well as hidden states, so its n-gram
    /// request state requires recovering the emitted ID before the next forward.
    pub fn forward_arr(
        &self,
        token: &Array,
        cache: &mut Qwen4ExpCache,
        device: Device,
    ) -> Result<Array> {
        if token.shape() != [1]
            || !matches!(token.dtype(), rmlx_mlx::Dtype::I32 | rmlx_mlx::Dtype::U32)
        {
            return Err(Error::Model(format!(
                "Qwen4 decode token must be I32 or U32 [1], got {:?} {:?}",
                token.shape(),
                token.dtype()
            )));
        }
        let bytes = token.to_bytes()?;
        let raw: [u8; 4] = bytes
            .get(..4)
            .ok_or_else(|| {
                Error::Model("Qwen4 decode token buffer is shorter than 4 bytes".into())
            })?
            .try_into()
            .map_err(|_| Error::Model("Qwen4 decode token bytes are malformed".into()))?;
        let id = match token.dtype() {
            rmlx_mlx::Dtype::I32 => u32::try_from(i32::from_le_bytes(raw))
                .map_err(|id| Error::Model(format!("Qwen4 decode token is negative: {id}")))?,
            rmlx_mlx::Dtype::U32 => u32::from_le_bytes(raw),
            rmlx_mlx::Dtype::Bf16
            | rmlx_mlx::Dtype::F16
            | rmlx_mlx::Dtype::F32
            | rmlx_mlx::Dtype::U8 => {
                return Err(Error::Model("Qwen4 decode token must be I32 or U32".into()));
            }
        };
        self.forward_chunk(&[id], cache, device)
    }

    /// Apply the checkpoint's token embedding to a flat list of token IDs for
    /// a speculative drafter block. Returned shape is `[1, sequence, hidden]`.
    pub fn embed_tokens_raw(&self, ids: &[i32], device: Device) -> Result<Array> {
        if ids.is_empty()
            || ids
                .iter()
                .any(|&id| id < 0 || id as usize >= self.cfg.vocab_size)
        {
            return Err(Error::Model(
                "Qwen4 raw embedding requires non-empty in-vocabulary token IDs".into(),
            ));
        }
        let input_ids = Array::from_i32_slice(ids, &[ids.len() as i32])?;
        let embedded = self.embed_tokens.forward(&input_ids, device)?;
        embedded.reshape(&[1, ids.len() as i32, self.cfg.hidden_size as i32], device)
    }

    /// Apply Qwen4's output vocabulary projection to an already HC-mixed
    /// hidden. Qwen4 has no separate final RMSNorm; the final HC mixer is the
    /// output normalization contract and must not be applied a second time.
    pub fn logits_from_final_hidden(&self, hidden: &Array, device: Device) -> Result<Array> {
        if hidden.shape().len() != 3
            || hidden.shape().first() != Some(&1)
            || hidden.shape().last() != Some(&(self.cfg.hidden_size as i32))
        {
            return Err(Error::Model(format!(
                "Qwen4 output head expects [1, sequence, {}], got {:?}",
                self.cfg.hidden_size,
                hidden.shape()
            )));
        }
        match &self.lm_head {
            Some(head) => head.forward(hidden, device),
            None => self.embed_tokens.as_linear(hidden, device),
        }
    }

    /// Export the text embedding output for full-checkpoint parity diagnostics.
    #[cfg(test)]
    pub(crate) fn embed_tokens_for_parity(&self, ids: &[u32], device: Device) -> Result<Array> {
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size) {
            return Err(Error::Model(
                "Qwen4 embedding parity requires non-empty in-vocabulary token IDs".into(),
            ));
        }
        let sequence = i32::try_from(ids.len())
            .map_err(|_| Error::Model("Qwen4 input sequence exceeds i32".into()))?;
        let ids_i32 = ids
            .iter()
            .map(|&id| {
                i32::try_from(id)
                    .map_err(|_| Error::Model("Qwen4 token ID exceeds i32 range".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let input_ids = Array::from_i32_slice(&ids_i32, &[sequence])?;
        self.embed_tokens
            .forward(&input_ids, device)?
            .reshape(&[1, sequence, self.cfg.hidden_size as i32], device)
    }

    /// Uncached text forward. Returns the last-position logits
    /// `[1, 1, vocab_size]`; recurrent GDN state begins at zero and QSA uses a
    /// fresh indexer prefix. Kept as a reference path for chunk/cache checks.
    pub fn forward_seq(&self, ids: &[u32], device: Device) -> Result<Array> {
        self.forward_seq_inner(ids, &[], device, None)
            .map(|(logits, _, _)| logits)
    }

    /// Uncached verifier forward with selected Qwen4 target hidden taps.
    ///
    /// Each tap is the per-layer hyper-connection-mixed `[1, sequence,
    /// hidden_size]` value used by Qwen4's reference `capture_layer_ids`
    /// contract (not the flattened four-stream residual). The returned tap
    /// tensor is concatenated in the supplied, strictly increasing layer order
    /// as `[1, sequence, tap_count * hidden_size]`; logits remain
    /// `[1, 1, vocab_size]` at the final token. This is a weights/math seam for
    /// verifier integrations; it deliberately uses fresh recurrent/QSA/PLE
    /// state and is not the cached serving/speculative round path.
    pub fn forward_seq_with_hidden_taps(
        &self,
        ids: &[u32],
        capture_layer_ids: &[usize],
        device: Device,
    ) -> Result<(Array, Array)> {
        if capture_layer_ids.is_empty()
            || capture_layer_ids
                .iter()
                .any(|&layer| layer >= self.layers.len())
            || capture_layer_ids.windows(2).any(|pair| {
                pair.first()
                    .zip(pair.get(1))
                    .is_some_and(|(left, right)| left >= right)
            })
        {
            return Err(Error::Config(
                "Qwen4 hidden taps must be non-empty, in-range, and strictly increasing".into(),
            ));
        }
        let (logits, taps, _) = self.forward_seq_inner(ids, capture_layer_ids, device, None)?;
        let taps = taps.ok_or_else(|| {
            Error::Model("Qwen4 hidden-tap forward did not produce requested captures".into())
        })?;
        Ok((logits, taps))
    }

    /// Capture layer-0 sub-block outputs for full-checkpoint parity diagnosis.
    /// Ordered outputs: attention-HC mixed input, attention branch, residual
    /// after attention, MLP-HC mixed input, MoE branch, and residual after MLP.
    #[cfg(test)]
    pub(crate) fn forward_seq_layer_probes(
        &self,
        ids: &[u32],
        layer_idx: usize,
        device: Device,
    ) -> Result<(Array, Vec<Array>)> {
        if layer_idx >= self.layers.len() {
            return Err(Error::Config("Qwen4 probe layer is out of range".into()));
        }
        let (logits, _, probes) = self.forward_seq_inner(ids, &[], device, Some(layer_idx))?;
        Ok((logits, probes))
    }

    fn forward_seq_inner(
        &self,
        ids: &[u32],
        capture_layer_ids: &[usize],
        device: Device,
        probe_layer: Option<usize>,
    ) -> Result<(Array, Option<Array>, Vec<Array>)> {
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size) {
            return Err(Error::Model(
                "Qwen4 forward requires non-empty in-vocabulary token IDs".into(),
            ));
        }
        let sequence = i32::try_from(ids.len())
            .map_err(|_| Error::Model("Qwen4 input sequence exceeds i32".into()))?;
        let ids_i32 = ids
            .iter()
            .map(|&id| {
                i32::try_from(id)
                    .map_err(|_| Error::Model("Qwen4 token ID exceeds i32 range".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let input_ids = Array::from_i32_slice(&ids_i32, &[sequence])?;
        let embedded = self.embed_tokens.forward(&input_ids, device)?;
        let embedded = embedded.reshape(&[1, sequence, self.cfg.hidden_size as i32], device)?;
        let stream_view = rmlx_mlx::expand_dims(&embedded, 2, device)?;
        let hyper = broadcast_to(
            &stream_view,
            &[
                1,
                sequence,
                self.cfg.hc_count as i32,
                self.cfg.hidden_size as i32,
            ],
            device,
        )?
        .reshape(
            &[
                1,
                sequence,
                (self.cfg.hc_count * self.cfg.hidden_size) as i32,
            ],
            device,
        )?;
        let tokens = vec![ids.to_vec()];
        let mut hidden = hyper;
        let mut captured = Vec::with_capacity(capture_layer_ids.len());
        let mut probes = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if probe_layer == Some(layer_idx) {
                let probe_input = hidden.try_clone()?;
                hidden = layer.forward_uncached_with_probes(
                    &hidden,
                    &tokens,
                    None,
                    0,
                    self.cfg.hc_count,
                    self.cfg.hidden_size,
                    device,
                    Some(&mut probes),
                )?;
                let _ = self
                    .final_hc
                    .forward_with_probes(&hidden, device, Some(&mut probes))?;
                // Keep the layer input as a final, stable-index diagnostic so
                // detailed stage probe indices remain unchanged.
                probes.push(probe_input);
            } else {
                hidden = layer.forward_uncached(
                    &hidden,
                    &tokens,
                    None,
                    0,
                    self.cfg.hc_count,
                    self.cfg.hidden_size,
                    device,
                )?;
            }
            if capture_layer_ids.binary_search(&layer_idx).is_ok() {
                let (tap, no_injection) = self.final_hc.forward(&hidden, device)?;
                if no_injection.is_some() {
                    return Err(Error::Model(
                        "Qwen4 captured hyper-connection unexpectedly injected a block".into(),
                    ));
                }
                captured.push(tap);
            }
        }
        let (hidden, no_injection) = self.final_hc.forward(&hidden, device)?;
        if no_injection.is_some() {
            return Err(Error::Model(
                "Qwen4 final hyper-connection must not inject a block".into(),
            ));
        }
        // Qwen4 has no final RMSNorm: the final hyper-connection mixer
        // normalizes each stream before combining them, then the LM head reads
        // the merged hidden state directly (matching mlx_lm's Qwen4ExpModel).
        let logits = match &self.lm_head {
            Some(head) => head.forward(&hidden, device)?,
            None => self.embed_tokens.as_linear(&hidden, device)?,
        };
        let logits = logits.slice(
            &[0, sequence - 1, 0],
            &[1, sequence, self.cfg.vocab_size as i32],
            &[1, 1, 1],
            device,
        )?;
        let taps = if captured.is_empty() {
            None
        } else {
            let refs: Vec<&Array> = captured.iter().collect();
            Some(concatenate(&refs, 2, device)?)
        };
        Ok((logits, taps, probes))
    }
}

/// Per-request state for incremental Qwen4 text generation. A cache is bound
/// to the model instance that created it; discard it after any failed chunk.
#[allow(missing_debug_implementations)]
struct Qwen4SpeculativeRoundState {
    base_offset: i32,
}

/// Per-request state for incremental Qwen4 text generation. A cache is bound
/// to the model instance that created it; discard it after any failed chunk.
#[allow(missing_debug_implementations)]
pub struct Qwen4ExpCache {
    model_identity: u64,
    offset: i32,
    max_seq: i32,
    in_prefill: bool,
    poisoned: bool,
    speculative_round: Option<Qwen4SpeculativeRoundState>,
    layers: Vec<Qwen4DecoderState>,
}

impl Qwen4ExpCache {
    fn validate_model(&self, model_identity: u64) -> Result<()> {
        if self.model_identity != model_identity {
            return Err(Error::Model(
                "Qwen4 cache belongs to a different model instance".into(),
            ));
        }
        if self.poisoned {
            return Err(Error::Model(
                "Qwen4 request cache was invalidated by an earlier failed forward".into(),
            ));
        }
        Ok(())
    }

    /// Whether the QSA K/V caches are in bulk-prefill mode.
    pub fn in_prefill(&self) -> bool {
        self.in_prefill
    }

    /// Number of successfully processed prompt/generation tokens.
    pub fn offset(&self) -> i32 {
        self.offset
    }

    /// Configured per-request sequence ceiling.
    pub fn max_seq(&self) -> i32 {
        self.max_seq
    }

    /// On-device request-state estimate after all dependent kernels have been
    /// evaluated. Includes GDN, target KV, QSA indexer metadata, and PLE tail.
    pub fn resident_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(Qwen4DecoderState::resident_bytes)
            .fold(0u64, u64::saturating_add)
    }
}
