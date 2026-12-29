//! Qwen4 decoder block: four-stream HC around hybrid attention and sparse MoE.
//!
//! The request state remains explicit and owned by the model-level cache so
//! recurrent, sparse-indexer, and PLE state cannot leak between agents.

use rmlx_core::error::{Error, Result};
use rmlx_kv_quant::{KvCache, KvQuant, LinearAttnCache};
use rmlx_mlx::{add, Array, Device};

use crate::qwen3_5_moe::{gated_delta_net::GatedDeltaNet, moe::SparseMoeBlock};

use super::{
    hyper_connection::{inject_streams, inject_streams_decode, HyperConnection},
    ple_layer::{Qwen4PleLayer, Qwen4PleState},
    qsa::QsaAttention,
    qsa_cache::QsaIndexerCache,
};

#[allow(missing_debug_implementations)]
pub(super) enum AttentionBlock {
    GatedDelta(GatedDeltaNet),
    Qsa(QsaAttention),
}

#[allow(missing_debug_implementations)]
pub(super) struct Qwen4DecoderLayer {
    attention: AttentionBlock,
    mlp: SparseMoeBlock,
    attention_hc: HyperConnection,
    mlp_hc: HyperConnection,
    ple: Option<Qwen4PleLayer>,
}

enum AttentionRequestCache {
    GatedDelta(LinearAttnCache),
    Qsa(Box<QsaIndexerCache>),
}

/// Request-local state for one Qwen4 decoder layer.
#[allow(missing_debug_implementations)]
pub(super) struct Qwen4DecoderState {
    attention: AttentionRequestCache,
    ple: Option<Qwen4PleState>,
}

impl Qwen4DecoderState {
    pub(super) fn arm_speculative_tape(&mut self) {
        if let AttentionRequestCache::GatedDelta(cache) = &mut self.attention {
            cache.arm_tape();
        }
    }

    pub(super) fn commit_speculative_round(&mut self) {
        if let AttentionRequestCache::GatedDelta(cache) = &mut self.attention {
            let _ = cache.take_tape();
        }
    }

    pub(super) fn rollback_attention(
        &mut self,
        round_len: usize,
        kept: usize,
        target_offset: i32,
        device: Device,
    ) -> Result<()> {
        match &mut self.attention {
            AttentionRequestCache::GatedDelta(cache) => {
                crate::speculative::round_common::rollback_single_gdn_tape(
                    cache, round_len, kept, device,
                )?;
            }
            AttentionRequestCache::Qsa(cache) => cache.truncate_to(target_offset, device)?,
        }
        Ok(())
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        let attention = match &self.attention {
            AttentionRequestCache::GatedDelta(cache) => cache.resident_bytes(),
            AttentionRequestCache::Qsa(cache) => cache.resident_bytes(),
        };
        let ple = self.ple.as_ref().map_or(0, Qwen4PleState::resident_bytes);
        attention.saturating_add(ple)
    }

    pub(super) fn enter_prefill(&mut self) {
        if let AttentionRequestCache::Qsa(cache) = &mut self.attention {
            cache.enter_prefill();
        }
    }

    pub(super) fn exit_prefill(&mut self, device: Device) -> Result<()> {
        if let AttentionRequestCache::Qsa(cache) = &mut self.attention {
            cache.exit_prefill(device)?;
        }
        Ok(())
    }

    pub(super) fn eval_prefill_state(&self) -> Result<()> {
        match &self.attention {
            AttentionRequestCache::Qsa(cache) => cache.eval_prefill_state()?,
            AttentionRequestCache::GatedDelta(cache) => cache.eval_for_spill()?,
        }
        if let Some(ple) = &self.ple {
            ple.eval_state()?;
        }
        Ok(())
    }
}

impl Qwen4DecoderLayer {
    pub(super) fn new(
        attention: AttentionBlock,
        mlp: SparseMoeBlock,
        attention_hc: HyperConnection,
        mlp_hc: HyperConnection,
        ple: Option<Qwen4PleLayer>,
    ) -> Self {
        Self {
            attention,
            mlp,
            attention_hc,
            mlp_hc,
            ple,
        }
    }

    pub(super) fn arm_speculative_round(&self, state: &mut Qwen4DecoderState) -> Result<()> {
        if let (Some(_), Some(ple_state)) = (&self.ple, &mut state.ple) {
            ple_state.arm_speculative()?;
        } else if self.ple.is_some() != state.ple.is_some() {
            return Err(Error::Model(
                "Qwen4 PLE layer/request-state mismatch".into(),
            ));
        }
        state.arm_speculative_tape();
        Ok(())
    }

    pub(super) fn commit_speculative_round(&self, state: &mut Qwen4DecoderState) {
        state.commit_speculative_round();
        if let (Some(_), Some(ple_state)) = (&self.ple, &mut state.ple) {
            ple_state.commit_speculative();
        }
    }

    pub(super) fn rollback_speculative_round(
        &self,
        state: &mut Qwen4DecoderState,
        round_len: usize,
        kept: usize,
        target_offset: i32,
        device: Device,
    ) -> Result<()> {
        state.rollback_attention(round_len, kept, target_offset, device)?;
        match (&self.ple, &mut state.ple) {
            (Some(ple), Some(ple_state)) => ple.rollback_speculative(ple_state, kept, device)?,
            (None, None) => {}
            _ => {
                return Err(Error::Model(
                    "Qwen4 PLE layer/request-state mismatch during rollback".into(),
                ))
            }
        }
        Ok(())
    }

    /// Build isolated per-request state for this layer.
    pub(super) fn new_request_state(
        &self,
        kv_quant: KvQuant,
        batch_size: usize,
        max_seq: i32,
    ) -> Result<Qwen4DecoderState> {
        let attention = match &self.attention {
            AttentionBlock::GatedDelta(_) => {
                AttentionRequestCache::GatedDelta(LinearAttnCache::new())
            }
            // kv-layer-quants: uniform — each QSA layer has its own runtime-selected codec; GDN layers use recurrent state, not KV.
            AttentionBlock::Qsa(_) => AttentionRequestCache::Qsa(Box::new(QsaIndexerCache::new(
                KvCache::with_quant_max_seq(kv_quant, max_seq),
            )?)),
        };
        let ple = self
            .ple
            .as_ref()
            .map(|layer| layer.new_request_state(batch_size));
        Ok(Qwen4DecoderState { attention, ple })
    }

    /// Cached chunk path. The caller owns one `Qwen4DecoderState` per request;
    /// the QSA wrapper commits selector metadata only after target K/V succeeds.
    #[allow(
        clippy::too_many_arguments,
        reason = "decoder operation requires explicit request state and model geometry"
    )]
    pub(super) fn forward_cached(
        &self,
        hyper: &Array,
        token_ids: &[Vec<u32>],
        state: &mut Qwen4DecoderState,
        offset: i32,
        streams: usize,
        hidden_size: usize,
        device: Device,
    ) -> Result<Array> {
        let hyper = match (&self.ple, &mut state.ple) {
            (Some(ple), Some(ple_state)) => add(
                hyper,
                &ple.forward_cached(hyper, token_ids, ple_state, device)?,
                device,
            )?,
            (None, None) => hyper.try_clone()?,
            _ => {
                return Err(Error::Model(
                    "Qwen4 PLE layer/request-state presence mismatch".into(),
                ));
            }
        };
        let (mixed, injection) = self.attention_hc.forward(&hyper, device)?;
        let gates = injection.ok_or_else(|| {
            Error::Model(
                "Qwen4 attention hyper-connection unexpectedly has no injection projection".into(),
            )
        })?;
        let branch = match (&self.attention, &mut state.attention) {
            (AttentionBlock::GatedDelta(gdn), AttentionRequestCache::GatedDelta(cache)) => {
                gdn.forward(&mixed, Some(cache), device)?
            }
            (AttentionBlock::Qsa(qsa), AttentionRequestCache::Qsa(cache)) => {
                qsa.forward(&mixed, offset, Some(cache.as_mut()), device)?
            }
            _ => {
                return Err(Error::Model(
                    "Qwen4 attention layer/request-cache type mismatch".into(),
                ));
            }
        };
        let hyper = inject_streams_decode(&hyper, &branch, &gates, streams, hidden_size, device)?;
        let (mixed, injection) = self.mlp_hc.forward(&hyper, device)?;
        let gates = injection.ok_or_else(|| {
            Error::Model(
                "Qwen4 MLP hyper-connection unexpectedly has no injection projection".into(),
            )
        })?;
        let branch = self.mlp.forward(&mixed, device)?;
        inject_streams_decode(&hyper, &branch, &gates, streams, hidden_size, device)
    }

    /// Full-sequence layer math without request cache. `hyper` is the complete
    /// residual stream `[batch, sequence, hc_count * hidden_size]`.
    pub(super) fn forward_uncached(
        &self,
        hyper: &Array,
        token_ids: &[Vec<u32>],
        linear_cache: Option<&mut LinearAttnCache>,
        offset: i32,
        streams: usize,
        hidden_size: usize,
        device: Device,
    ) -> Result<Array> {
        self.forward_uncached_with_probes(
            hyper,
            token_ids,
            linear_cache,
            offset,
            streams,
            hidden_size,
            device,
            None,
        )
    }

    /// Uncached layer path with optional ordered intermediates for checkpoint
    /// parity diagnosis: attention-HC input, attention branch, post-attention
    /// residual, MLP-HC input, MoE branch, and final four-stream residual.
    pub(super) fn forward_uncached_with_probes(
        &self,
        hyper: &Array,
        token_ids: &[Vec<u32>],
        linear_cache: Option<&mut LinearAttnCache>,
        offset: i32,
        streams: usize,
        hidden_size: usize,
        device: Device,
        mut probes: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        let (hyper, ple_output) = match &self.ple {
            Some(ple) => {
                let output = match probes.as_deref_mut() {
                    Some(captures) => {
                        ple.forward_uncached_with_probes(hyper, token_ids, device, Some(captures))?
                    }
                    None => ple.forward_uncached(hyper, token_ids, device)?,
                };
                (add(hyper, &output, device)?, Some(output))
            }
            None => (hyper.try_clone()?, None),
        };
        if let Some(captures) = probes.as_deref_mut() {
            if let Some(ple_output) = ple_output {
                captures.push(ple_output);
                captures.push(hyper.try_clone()?);
            }
        }
        let (mixed, injection) = self.attention_hc.forward(&hyper, device)?;
        let gates = injection.ok_or_else(|| {
            Error::Model(
                "Qwen4 attention hyper-connection unexpectedly has no injection projection".into(),
            )
        })?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(mixed.try_clone()?);
        }
        let branch = match &self.attention {
            AttentionBlock::GatedDelta(gdn) => match probes.as_deref_mut() {
                Some(captures) => {
                    gdn.forward_with_probes(&mixed, linear_cache, device, Some(captures))?
                }
                None => gdn.forward(&mixed, linear_cache, device)?,
            },
            AttentionBlock::Qsa(qsa) => qsa.forward(&mixed, offset, None, device)?,
        };
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(branch.try_clone()?);
        }
        let hyper = inject_streams(&hyper, &branch, &gates, streams, hidden_size, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(hyper.try_clone()?);
        }

        let (mixed, injection) = self.mlp_hc.forward(&hyper, device)?;
        let gates = injection.ok_or_else(|| {
            Error::Model(
                "Qwen4 MLP hyper-connection unexpectedly has no injection projection".into(),
            )
        })?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(mixed.try_clone()?);
        }
        let branch = match probes.as_deref_mut() {
            Some(captures) => self
                .mlp
                .forward_with_probes(&mixed, device, Some(captures))?,
            None => self.mlp.forward(&mixed, device)?,
        };
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(branch.try_clone()?);
        }
        let output = inject_streams(&hyper, &branch, &gates, streams, hidden_size, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(output.try_clone()?);
        }
        Ok(output)
    }
}
