//! Request generation for the native Qwen4-Exp text path.
//!
//! Prompt-cache and speculative-draft hooks stay disabled until their state
//! snapshots include Qwen4's PLE and QSA indexer metadata.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use rmlx_core::cancel::ensure_not_cancelled;
use rmlx_core::error::{Error, Result};
use rmlx_kv_quant::KvQuant;
use rmlx_mlx::{Array, Device};
use rmlx_runtime::{count_nan_in_bytes, max_abs_from_bytes};

use crate::{
    constraint::ConstraintEngine,
    decode_loop::{
        capture_logprobs, choose_token, pipelined_decode, reject_nan_prefill, DecodeCtx, ProbeStep,
    },
    sampler::{Pcg32, PenaltyConfig, SamplerConfig},
};

use super::model::Qwen4ExpText;

/// Greedy/sampled text generation for Qwen4, with request-isolated GDN, QSA,
/// and PLE state. Prefix caching and speculative decoding are intentionally not
/// enabled until their snapshot/draft contracts include all Qwen4 state.
#[allow(clippy::too_many_arguments)]
pub fn generate_greedy<'a>(
    model: &Qwen4ExpText,
    tokenizer: &'a tokenizers::Tokenizer,
    prompt_ids: &[u32],
    n_tokens: usize,
    device: Device,
    kv_quant: KvQuant,
    max_ctx_override: Option<i32>,
    _prompt_cache_slots: usize,
    eos_ids: &'a [u32],
    step_fn: &'a mut dyn FnMut(&ProbeStep) -> Option<u32>,
    mut constraint: Option<&'a mut dyn ConstraintEngine>,
    sampler_cfg: &'a SamplerConfig,
    rng: &'a mut Pcg32,
    penalty_cfg: &'a PenaltyConfig,
    token_history: &'a mut Vec<u32>,
    cancel: &AtomicBool,
) -> Result<Vec<ProbeStep>> {
    if n_tokens == 0 {
        return Ok(Vec::new());
    }
    if prompt_ids.is_empty() {
        return Err(Error::Model(
            "Qwen4 generation requires a non-empty prompt".into(),
        ));
    }

    let resolved = crate::context::resolve_context(&model.cfg.context, max_ctx_override)?;
    let prompt_len = i32::try_from(prompt_ids.len())
        .map_err(|_| Error::Model("Qwen4 prompt length exceeds i32".into()))?;
    if prompt_len > resolved.ceiling {
        return Err(Error::Model(format!(
            "Qwen4 prompt length {prompt_len} exceeds context ceiling {}",
            resolved.ceiling
        )));
    }
    let n_tokens = n_tokens.min((resolved.ceiling - prompt_len) as usize);
    if n_tokens == 0 {
        return Ok(Vec::new());
    }
    let mut cache = model.new_cache_with_max_seq(kv_quant, resolved.ceiling)?;
    let prefill_chunk = crate::prefill_chunk::prefill_chunk_for("qwen4_exp").max(1);
    let prefill_started = Instant::now();
    model.enter_prefill(&mut cache)?;
    let prefill = (|| -> Result<Array> {
        let chunks: Vec<&[u32]> = prompt_ids.chunks(prefill_chunk).collect();
        let mut last = None;
        for (index, chunk) in chunks.iter().enumerate() {
            ensure_not_cancelled(cancel)?;
            let logits = model.forward_chunk(chunk, &mut cache, device)?;
            if index + 1 == chunks.len() {
                last = Some(logits);
            } else {
                model.eval_prefill_state(&cache)?;
                crate::decode_loop::release_chunk_buffers("qwen4_exp", index);
            }
        }
        last.ok_or_else(|| Error::Model("Qwen4 prefill produced no logits".into()))
    })();
    let exit_result = model.exit_prefill(&mut cache, device);
    let logits = match (prefill, exit_result) {
        (Ok(logits), Ok(())) => logits,
        (Err(error), _) | (Ok(_), Err(error)) => return Err(error),
    };
    let logits_flat = logits.reshape(&[1, model.cfg.vocab_size as i32], device)?;
    logits_flat.eval()?;
    let logit_bytes = logits_flat.to_bytes()?;
    let nan_count = count_nan_in_bytes(&logit_bytes, logits_flat.dtype());
    let max_abs_logit = max_abs_from_bytes(&logit_bytes, logits_flat.dtype());
    reject_nan_prefill(
        "Qwen4MoeForConditionalGeneration",
        logits_flat.dtype(),
        nan_count,
        max_abs_logit,
        prompt_ids.len(),
    )?;

    let mut steps = Vec::with_capacity(n_tokens);
    let mut ctx = DecodeCtx {
        tokenizer,
        vocab: model.cfg.vocab_size as i32,
        n_tokens,
        device,
        eos_ids,
        step_fn,
        constraint: constraint.take(),
        sampler_cfg,
        rng,
        penalty_cfg,
        token_history,
        arch: "Qwen4MoeForConditionalGeneration",
        resolve_pieces: false,
    };
    let mask_active = ctx.constraint.as_ref().is_some_and(|c| c.wants_mask());
    let selected = choose_token(&mut ctx, &logits_flat, mask_active)?;
    selected.eval()?;
    let selected_bytes = selected.to_bytes()?;
    let first_id = selected_i32(&selected_bytes)?;
    if let Some(constraint) = ctx.constraint.as_mut() {
        constraint.advance(first_id);
    }
    let piece = tokenizer
        .id_to_token(first_id)
        .unwrap_or_else(|| format!("<unk:{first_id}>"));
    let logprobs = (sampler_cfg.top_logprobs_k > 0)
        .then(|| capture_logprobs(&logits_flat, &selected, sampler_cfg.top_logprobs_k as usize))
        .flatten();
    steps.push(ProbeStep {
        token_id: first_id,
        piece: piece.into_boxed_str(),
        max_abs_logit,
        nan_count,
        logprobs,
    });
    if let Some(step) = steps.last() {
        let _ = (ctx.step_fn)(step);
    }
    ctx.token_history.push(first_id);
    if eos_ids.contains(&first_id) || n_tokens == 1 {
        tracing::info!(
            target: "decode_profile",
            arch = "Qwen4MoeForConditionalGeneration",
            prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0,
            n_steps = 0,
            "decode_profile (qwen4 prefill complete)"
        );
        return Ok(steps);
    }

    let (stats, post_decode) = pipelined_decode(&mut ctx, first_id, &mut steps, cancel, |token| {
        model.forward_arr(token, &mut cache, device)
    })?;
    let forward_ms = (stats.forward_total_ns as f64) / 1.0e6;
    let eval_ms = (stats.eval_total_ns as f64) / 1.0e6;
    let step_ms = (stats.step_total_ns as f64) / 1.0e6;
    let n = f64::from(stats.decode_steps.max(1));
    tracing::info!(
        target: "decode_profile",
        arch = "Qwen4MoeForConditionalGeneration",
        n_steps = stats.decode_steps,
        prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0 - step_ms,
        forward_total_ms = forward_ms,
        eval_total_ms = eval_ms,
        step_total_ms = step_ms,
        forward_per_step_ms = forward_ms / n,
        eval_per_step_ms = eval_ms / n,
        "decode_profile"
    );
    model.kv_bytes.store(cache.resident_bytes(), post_decode);
    Ok(steps)
}

fn selected_i32(bytes: &[u8]) -> Result<u32> {
    let raw: [u8; 4] = bytes
        .get(..4)
        .ok_or_else(|| Error::Model("Qwen4 sampler returned a token shorter than i32".into()))?
        .try_into()
        .map_err(|_| Error::Model("Qwen4 sampler returned malformed token bytes".into()))?;
    let token = i32::from_le_bytes(raw);
    u32::try_from(token)
        .map_err(|_| Error::Model(format!("Qwen4 sampler returned negative token {token}")))
}
