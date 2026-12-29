//! Four-stream Qwen4 hyper-connection projections.
//!
//! `block_inject_weight` is an independent projection in the checkpoint and
//! reference model; keep it separate from the low-rank stream-mixing projection.

#![allow(
    dead_code,
    reason = "Qwen4 components are wired incrementally; remove once the full decoder dispatch uses these helpers"
)]
#![allow(
    clippy::indexing_slicing,
    reason = "fixed-rank shapes are checked immediately before indexing"
)]

use std::sync::{Arc, Mutex, OnceLock};

use rmlx_core::error::{Error, Result};
use rmlx_mlx::compile::{compile, Closure};
use rmlx_mlx::{
    add, divide, multiply, rsqrt, scalar_f32, sigmoid, silu, sum_axis, sum_axis_keepdims, Array,
    Device, Dtype,
};
use rustc_hash::FxHashMap;

use crate::layers::Linear;

/// One Qwen4 hyper-connection mixer (attention/MLP residual or final stream merge).
#[allow(missing_debug_implementations)]
pub(super) struct HyperConnection {
    /// Learned scale after per-stream RMS normalization; shape `[hc * hidden]`.
    norm_weight: Array,
    /// Projects normalized streams to the low-rank mixer state.
    down: Linear,
    /// Expands low-rank mixer state into one gate per stream/channel.
    up: Linear,
    inject_projection: Option<Linear>,
    streams: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
}

impl HyperConnection {
    /// Construct a layer-level mixer with an independent block-injection projection.
    pub(super) fn with_inject(
        norm_weight: Array,
        down: Linear,
        up: Linear,
        inject_projection: Linear,
        streams: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
    ) -> Self {
        Self {
            norm_weight,
            down,
            up,
            inject_projection: Some(inject_projection),
            streams,
            hidden,
            lowrank,
            eps,
        }
    }

    /// Construct the final stream mixer, which has no block-injection projection.
    pub(super) fn final_mix(
        norm_weight: Array,
        down: Linear,
        up: Linear,
        streams: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
    ) -> Self {
        Self {
            norm_weight,
            down,
            up,
            inject_projection: None,
            streams,
            hidden,
            lowrank,
            eps,
        }
    }

    /// Normalize and combine the HC streams. Layer mixers return the combined
    /// hidden state plus a per-stream residual injection scale; final mixers
    /// return the combined hidden state and no injection.
    pub(super) fn forward(&self, hyper: &Array, device: Device) -> Result<(Array, Option<Array>)> {
        self.forward_with_probes(hyper, device, None)
    }

    /// Same math as `forward`, optionally retaining ordered intermediate arrays
    /// for full-checkpoint reference parity diagnosis.
    pub(super) fn forward_with_probes(
        &self,
        hyper: &Array,
        device: Device,
        mut probes: Option<&mut Vec<Array>>,
    ) -> Result<(Array, Option<Array>)> {
        let shape = hyper.shape();
        if shape.len() != 3 || shape[2] != (self.streams * self.hidden) as i32 {
            return Err(Error::Model(format!(
                "qwen4 hyper-connection: expected [batch, seq, {}], got {:?}",
                self.streams * self.hidden,
                shape
            )));
        }
        let b = shape[0];
        let s = shape[1];
        if probes.is_none() && s == 1 && device == Device::Gpu {
            return self.forward_decode_compiled(hyper, b, device);
        }
        let grouped = hyper.reshape(&[b, s, self.streams as i32, self.hidden as i32], device)?;
        // Match Qwen4ExpRMSNorm: normalization and the centered gamma scale
        // are computed in F32, then rounded once to the activation dtype.
        // The fused RMSNorm wrapper rounds to BF16 before applying gamma and
        // is not numerically equivalent for these zero-centered HC weights.
        let grouped_f32 = grouped.astype(Dtype::F32, device)?;
        let square = multiply(&grouped_f32, &grouped_f32, device)?;
        let mean_square = divide(
            &sum_axis_keepdims(&square, -1, device)?,
            &scalar_f32(self.hidden as f32),
            device,
        )?;
        let inv_denominator = rsqrt(&add(&mean_square, &scalar_f32(self.eps), device)?, device)?;
        let normalized = multiply(&grouped_f32, &inv_denominator, device)?;
        let norm_scale = add(
            &self.norm_weight.astype(Dtype::F32, device)?,
            &scalar_f32(1.0),
            device,
        )?
        .reshape(&[1, 1, self.streams as i32, self.hidden as i32], device)?;
        let norm = multiply(&normalized, &norm_scale, device)?
            .astype(hyper.dtype(), device)?
            .reshape(&[b, s, (self.streams * self.hidden) as i32], device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(norm.try_clone()?);
        }
        let low = self.down.forward(&norm, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(low.try_clone()?);
        }
        if low.shape() != [b, s, self.lowrank as i32] {
            return Err(Error::Model(format!(
                "qwen4 hyper-connection: low-rank projection expected [batch, seq, {}], got {:?}",
                self.lowrank,
                low.shape()
            )));
        }
        let scale = scalar_f32(1.0 / self.streams as f32).astype(hyper.dtype(), device)?;
        let low_scaled = multiply(&low, &scale, device)?;
        let low = silu(&low_scaled, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(low_scaled.try_clone()?);
            captures.push(low.try_clone()?);
        }
        let up = self.up.forward(&low, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(up.try_clone()?);
        }
        let weights = sigmoid(&up, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(weights.try_clone()?);
        }
        let weights = weights.reshape(&[b, s, self.streams as i32, self.hidden as i32], device)?;
        let weighted = multiply(
            &weights,
            &grouped_norm_view(&norm, b, s, self.streams, self.hidden, device)?,
            device,
        )?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(weighted.try_clone()?);
        }
        let summed = sum_axis(&weighted, 2, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(summed.try_clone()?);
        }
        let average = multiply(&summed, &scale, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(average.try_clone()?);
        }

        let Some(inject_projection) = &self.inject_projection else {
            return Ok((average, None));
        };
        let projected = inject_projection.forward_qwen4_row_invariant(&norm, device)?;
        if projected.shape() != [b, s, self.streams as i32] {
            return Err(Error::Model(format!(
                "qwen4 hyper-connection: injection projection expected [batch, seq, {}], got {:?}",
                self.streams,
                projected.shape()
            )));
        }
        let scaled = multiply(&projected, &scale, device)?;
        let inject = multiply(
            &sigmoid(&scaled, device)?,
            &scalar_f32(2.0).astype(hyper.dtype(), device)?,
            device,
        )?;
        Ok((average, Some(inject)))
    }
}

// Decode (seq == 1) compiled HC path. Every elementwise stage is the same op
// sequence as `forward_with_probes`, only traced into `mx.compile`-style fused
// programs (mirroring the reference's `_qwen4_hyper_pointwise`), so the many
// tiny per-step kernels collapse. Output must stay bit-identical.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HcKey {
    kind: u8,
    streams: usize,
    hidden: usize,
    eps_bits: u32,
    dtype: u8,
}

static HC_COMPILED: OnceLock<Mutex<FxHashMap<HcKey, Arc<Closure>>>> = OnceLock::new();

fn dtype_tag(d: Dtype) -> u8 {
    match d {
        Dtype::Bf16 => 0,
        Dtype::F16 => 1,
        Dtype::F32 => 2,
        Dtype::U8 => 3,
        Dtype::U32 => 4,
        Dtype::I32 => 5,
    }
}

#[allow(clippy::expect_used, reason = "poisoned cache is unrecoverable")]
fn hc_compiled(key: HcKey, build: impl FnOnce() -> Closure) -> Result<Arc<Closure>> {
    let cache = HC_COMPILED.get_or_init(|| Mutex::new(FxHashMap::default()));
    if let Some(found) = cache.lock().expect("hc cache").get(&key) {
        return Ok(Arc::clone(found));
    }
    let compiled = Arc::new(compile(build())?);
    let mut guard = cache.lock().expect("hc cache");
    Ok(Arc::clone(guard.entry(key).or_insert(compiled)))
}

impl HyperConnection {
    pub(super) fn forward_decode_compiled(
        &self,
        hyper: &Array,
        b: i32,
        device: Device,
    ) -> Result<(Array, Option<Array>)> {
        let dt = hyper.dtype();
        let (streams, hidden, eps) = (self.streams, self.hidden, self.eps);
        let key = |kind: u8| HcKey {
            kind,
            streams,
            hidden,
            eps_bits: eps.to_bits(),
            dtype: dtype_tag(dt),
        };
        let (st, hd) = (streams as i32, hidden as i32);

        // Stage 1: F32 RMSNorm of the grouped streams -> flat `norm`.
        let norm_fn = hc_compiled(key(1), || {
            Closure::from_fn(move |inputs| {
                let hyper = &inputs[0];
                let weight = &inputs[1];
                let grouped = hyper.reshape(&[b, 1, st, hd], device)?;
                let grouped_f32 = grouped.astype(Dtype::F32, device)?;
                let square = multiply(&grouped_f32, &grouped_f32, device)?;
                let mean_square = divide(
                    &sum_axis_keepdims(&square, -1, device)?,
                    &scalar_f32(hidden as f32),
                    device,
                )?;
                let inv = rsqrt(&add(&mean_square, &scalar_f32(eps), device)?, device)?;
                let normalized = multiply(&grouped_f32, &inv, device)?;
                let scale = add(
                    &weight.astype(Dtype::F32, device)?,
                    &scalar_f32(1.0),
                    device,
                )?
                .reshape(&[1, 1, st, hd], device)?;
                let norm = multiply(&normalized, &scale, device)?
                    .astype(hyper.dtype(), device)?
                    .reshape(&[b, 1, st * hd], device)?;
                Ok(vec![norm])
            })
        })?;
        let norm = one(norm_fn.apply(&[hyper, &self.norm_weight])?)?;

        let low = self.down.forward(&norm, device)?;
        let act_fn = hc_compiled(key(2), || {
            Closure::from_fn(move |inputs| {
                let scale = scalar_f32(1.0 / streams as f32).astype(inputs[0].dtype(), device)?;
                let scaled = multiply(&inputs[0], &scale, device)?;
                Ok(vec![silu(&scaled, device)?])
            })
        })?;
        let low = one(act_fn.apply(&[&low])?)?;
        let up = self.up.forward(&low, device)?;

        // Stage 3: sigmoid gate, per-stream weighting, stream sum, average.
        let mix_fn = hc_compiled(key(3), || {
            Closure::from_fn(move |inputs| {
                let (up, norm) = (&inputs[0], &inputs[1]);
                let weights = sigmoid(up, device)?.reshape(&[b, 1, st, hd], device)?;
                let normed = norm.reshape(&[b, 1, st, hd], device)?;
                let weighted = multiply(&weights, &normed, device)?;
                let summed = sum_axis(&weighted, 2, device)?;
                let scale = scalar_f32(1.0 / streams as f32).astype(norm.dtype(), device)?;
                Ok(vec![multiply(&summed, &scale, device)?])
            })
        })?;
        let average = one(mix_fn.apply(&[&up, &norm])?)?;

        let Some(inject_projection) = &self.inject_projection else {
            return Ok((average, None));
        };
        let projected = inject_projection.forward_qwen4_row_invariant(&norm, device)?;
        let gate_fn = hc_compiled(key(4), || {
            Closure::from_fn(move |inputs| {
                let dt = inputs[0].dtype();
                let scale = scalar_f32(1.0 / streams as f32).astype(dt, device)?;
                let scaled = multiply(&inputs[0], &scale, device)?;
                Ok(vec![multiply(
                    &sigmoid(&scaled, device)?,
                    &scalar_f32(2.0).astype(dt, device)?,
                    device,
                )?])
            })
        })?;
        let inject = one(gate_fn.apply(&[&projected])?)?;
        Ok((average, Some(inject)))
    }
}

fn one(mut outs: Vec<Array>) -> Result<Array> {
    outs.pop().ok_or_else(|| {
        Error::Model("qwen4 compiled hyper-connection stage returned no output".into())
    })
}

/// Decode-only compiled residual injection (same ops as `inject_streams`).
pub(super) fn inject_streams_decode(
    hyper: &Array,
    block_output: &Array,
    gates: &Array,
    streams: usize,
    hidden: usize,
    device: Device,
) -> Result<Array> {
    let shape = hyper.shape();
    if device != Device::Gpu || shape.len() != 3 || shape[1] != 1 {
        return inject_streams(hyper, block_output, gates, streams, hidden, device);
    }
    if block_output.shape() != [shape[0], 1, hidden as i32]
        || gates.shape() != [shape[0], 1, streams as i32]
    {
        return Err(Error::Model(
            "qwen4 hyper-connection: incompatible injection shapes".into(),
        ));
    }
    let key = HcKey {
        kind: 5,
        streams,
        hidden,
        eps_bits: 0,
        dtype: dtype_tag(hyper.dtype()),
    };
    let b = shape[0];
    let f = hc_compiled(key, || {
        Closure::from_fn(move |inputs| {
            let (hyper, block, gates) = (&inputs[0], &inputs[1], &inputs[2]);
            let x = block.reshape(&[b, 1, 1, hidden as i32], device)?;
            let g = gates.reshape(&[b, 1, streams as i32, 1], device)?;
            let delta = multiply(&x, &g, device)?.reshape(&hyper.shape(), device)?;
            Ok(vec![add(hyper, &delta, device)?])
        })
    })?;
    one(f.apply(&[hyper, block_output, gates])?)
}

/// Add a block output to every residual stream with learned per-stream gates.
pub(super) fn inject_streams(
    hyper: &Array,
    block_output: &Array,
    gates: &Array,
    streams: usize,
    hidden: usize,
    device: Device,
) -> Result<Array> {
    let shape = hyper.shape();
    if shape.len() != 3
        || shape[2] != (streams * hidden) as i32
        || block_output.shape() != [shape[0], shape[1], hidden as i32]
        || gates.shape() != [shape[0], shape[1], streams as i32]
    {
        return Err(Error::Model(
            "qwen4 hyper-connection: incompatible injection shapes".into(),
        ));
    }
    let x = block_output.reshape(&[shape[0], shape[1], 1, hidden as i32], device)?;
    let g = gates.reshape(&[shape[0], shape[1], streams as i32, 1], device)?;
    let delta = multiply(&x, &g, device)?.reshape(&shape, device)?;
    add(hyper, &delta, device)
}

fn grouped_norm_view(
    normed_flat: &Array,
    batch: i32,
    seq: i32,
    streams: usize,
    hidden: usize,
    device: Device,
) -> Result<Array> {
    // The flat `norm` projection input still contains one separately normalized
    // group per stream. Reconstruct that axis for the weighted stream reduction.
    normed_flat.reshape(&[batch, seq, streams as i32, hidden as i32], device)
}
