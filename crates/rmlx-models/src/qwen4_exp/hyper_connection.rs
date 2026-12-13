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

use rmlx_core::error::{Error, Result};
use rmlx_mlx::{add, multiply, rms_norm, scalar_f32, sigmoid, silu, sum_axis, Array, Device};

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
        let grouped = hyper.reshape(&[b, s, self.streams as i32, self.hidden as i32], device)?;
        let norm = rms_norm(&grouped, None, self.eps, device)?;
        let norm_weight = self
            .norm_weight
            .reshape(&[1, 1, self.streams as i32, self.hidden as i32], device)?;
        // Qwen4's RMSNorm weights are centered at zero: the reference
        // multiplies normalized values by (1 + weight), not by weight.
        let norm_scale = add(
            &norm_weight,
            &scalar_f32(1.0).astype(hyper.dtype(), device)?,
            device,
        )?;
        let norm = multiply(&norm, &norm_scale, device)?;
        let norm = norm.reshape(&[b, s, (self.streams * self.hidden) as i32], device)?;
        let low = self.down.forward(&norm, device)?;
        if low.shape() != [b, s, self.lowrank as i32] {
            return Err(Error::Model(format!(
                "qwen4 hyper-connection: low-rank projection expected [batch, seq, {}], got {:?}",
                self.lowrank,
                low.shape()
            )));
        }
        let scale = scalar_f32(1.0 / self.streams as f32).astype(hyper.dtype(), device)?;
        let low = silu(&multiply(&low, &scale, device)?, device)?;
        let weights = sigmoid(&self.up.forward(&low, device)?, device)?;
        let weights = weights.reshape(&[b, s, self.streams as i32, self.hidden as i32], device)?;
        let weighted = multiply(
            &weights,
            &grouped_norm_view(&norm, b, s, self.streams, self.hidden, device)?,
            device,
        )?;
        let summed = sum_axis(&weighted, 2, device)?;
        let average = multiply(&summed, &scale, device)?;

        let Some(inject_projection) = &self.inject_projection else {
            return Ok((average, None));
        };
        let projected = inject_projection.forward(&norm, device)?;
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
