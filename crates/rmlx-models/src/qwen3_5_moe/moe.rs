//! Sparse MoE block (SparseMoeBlock), shared expert, switch MLP, and dense SwiGLU MLP.
//!
//! SparseMoeBlock:
//! Router: Linear -> softmax -> argpartition top-K -> gather scores -> optional normalize.
//! SwitchMlp: SwiGLU via gather_qmm (batched over experts).
//! SharedExpert: dense SwiGLU + sigmoid gate.
//!
//! DenseMlp: used by the PARO dense variant (Qwen3_5ForConditionalGeneration).

#![allow(clippy::struct_field_names)]
use rmlx_core::error::Result;
use rmlx_mlx::{
    add, argpartition, argsort, divide, expand_dims, floor_divide, multiply, scalar_f32, sigmoid,
    silu, softmax_precise, sum_axis, take_along_axis, Array, Device, Dtype,
};

use super::layers::Linear;

/// Flattened `n_tokens * top_k` count at or above which the expert dispatch
/// sorts indices for contiguous per-expert access (prefill). Below it (decode,
/// single token) the simple broadcast path is cheaper. Matches mlx-lm SwitchGLU.
const SORT_DISPATCH_THRESHOLD: i32 = 64;

#[allow(missing_debug_implementations)]
pub(super) struct SwitchMlp {
    pub(super) gate_proj: Linear,
    pub(super) up_proj: Linear,
    pub(super) down_proj: Linear,
    /// Route 2..=8-token blocks through the reference's short-block kernel.
    pub(super) qwen4_short_block_gate_up: bool,
}

impl SwitchMlp {
    /// Sorted (prefill) dispatch is chosen by flattened route count. Qwen4's
    /// reference keys the short-block path on `batch * top_k < 64` instead, so
    /// 2..=8-token blocks stay on the per-token path even when `n * top_k >= 64`.
    fn use_sorted_dispatch(&self, n_tokens: i32, top_k: i32) -> bool {
        if self.qwen4_short_block_gate_up
            && (2..=super::short_block_kernel::SHORT_BLOCK_MAX).contains(&n_tokens)
        {
            return false;
        }
        n_tokens * top_k >= SORT_DISPATCH_THRESHOLD
    }

    /// `(up, gate)` as `[n, top_k, inter]` from the short-block kernel, or
    /// `None` when the block is outside the kernel's domain.
    fn short_block_gate_up(
        &self,
        x: &Array,
        expert_indices: &Array,
        device: Device,
    ) -> Result<Option<(Array, Array)>> {
        use super::short_block_kernel::{short_block_gate_up, AffineExpert};
        let (
            Linear::Quantized {
                weight: uw,
                scales: us,
                biases: Some(ub),
                group_size: ug,
                bits: ubits,
                mode: um,
            },
            Linear::Quantized {
                weight: gw,
                scales: gs,
                biases: Some(gb),
                group_size: gg,
                bits: gbits,
                mode: gm,
            },
        ) = (&self.up_proj, &self.gate_proj)
        else {
            return Ok(None);
        };
        if um != "affine" || gm != "affine" {
            return Ok(None);
        }
        let n = expert_indices.shape()[0];
        let tk = expert_indices.shape()[1];
        let hidden = x.shape()[1];
        let x3 = x.reshape(&[1, n, hidden], device)?;
        let idx3 = expert_indices.reshape(&[1, n, tk], device)?;
        let up = AffineExpert {
            weight: uw,
            scales: us,
            biases: ub,
            group_size: *ug,
            bits: *ubits,
        };
        let gate = AffineExpert {
            weight: gw,
            scales: gs,
            biases: gb,
            group_size: *gg,
            bits: *gbits,
        };
        let Some((up_y, gate_y)) = short_block_gate_up(&up, &gate, &x3, &idx3, device)? else {
            return Ok(None);
        };
        let inter = up_y.shape()[3];
        Ok(Some((
            up_y.reshape(&[n, tk, inter], device)?,
            gate_y.reshape(&[n, tk, inter], device)?,
        )))
    }

    /// x: [n_tokens, hidden].
    /// expert_indices: [n_tokens, top_k] (i32).
    /// routing_weights: [n_tokens, top_k].
    /// Returns [n_tokens, hidden].
    #[allow(
        clippy::indexing_slicing,
        reason = "bounds established by construction: buffer sized at init, loop indices bounded by slice length, or layer index validated before call"
    )]
    pub(super) fn forward(
        &self,
        x: &Array,
        expert_indices: &Array,
        routing_weights: &Array,
        device: Device,
    ) -> Result<Array> {
        let s = expert_indices.shape();
        let n_tokens = s[0];
        let tk = s[1];

        // Multi-token (prefill) fast path: sort the flattened expert indices so
        // each expert's rows are contiguous, then dispatch gather_qmm with
        // sorted_indices=true and scatter the outputs back. Decode (single
        // token) keeps the simple broadcast path below. Mirrors mlx-lm SwitchGLU.
        if self.use_sorted_dispatch(n_tokens, tk) {
            return self.forward_sorted(x, expert_indices, routing_weights, device);
        }
        self.forward_broadcast(x, expert_indices, routing_weights, device)
    }

    fn forward_with_probes(
        &self,
        x: &Array,
        expert_indices: &Array,
        routing_weights: &Array,
        device: Device,
        probes: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        let shape = expert_indices.shape();
        if self.use_sorted_dispatch(shape[0], shape[1]) {
            return self.forward_sorted(x, expert_indices, routing_weights, device);
        }
        self.forward_broadcast_with_probes(x, expert_indices, routing_weights, device, probes)
    }

    /// Broadcast (per-token gather) expert forward. Used for the decode /
    /// single-token case; also the equivalence reference for `forward_sorted`.
    /// Result is mathematically identical to `forward_sorted` for any input.
    #[allow(
        clippy::indexing_slicing,
        reason = "bounds established by construction: index buffers sized from x/indices shapes"
    )]
    fn forward_broadcast(
        &self,
        x: &Array,
        expert_indices: &Array,
        routing_weights: &Array,
        device: Device,
    ) -> Result<Array> {
        self.forward_broadcast_with_probes(x, expert_indices, routing_weights, device, None)
    }

    fn forward_broadcast_with_probes(
        &self,
        x: &Array,
        expert_indices: &Array,
        routing_weights: &Array,
        device: Device,
        mut probes: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        // Expand x: [n, hidden] -> [n, 1, 1, hidden].
        let xe = expand_dims(x, -2, device)?;
        let xe = expand_dims(&xe, -2, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(xe.try_clone()?);
        }

        // Qwen4 reference: 2..=8 token blocks project gate/up through the
        // decode-exact short-block kernel instead of `gather_qmm`.
        let short = if self.qwen4_short_block_gate_up {
            self.short_block_gate_up(x, expert_indices, device)?
        } else {
            None
        };
        let (gate_3d, up_3d) = if let Some((up_3d, gate_3d)) = short {
            if let Some(captures) = probes.as_deref_mut() {
                captures.push(gate_3d.try_clone()?);
                captures.push(up_3d.try_clone()?);
                captures.push(gate_3d.try_clone()?);
                captures.push(up_3d.try_clone()?);
            }
            (gate_3d, up_3d)
        } else {
            let gate_raw = self
                .gate_proj
                .gather_forward(&xe, expert_indices, false, device)?;
            let up_raw = self
                .up_proj
                .gather_forward(&xe, expert_indices, false, device)?;
            if let Some(captures) = probes.as_deref_mut() {
                captures.push(gate_raw.try_clone()?);
                captures.push(up_raw.try_clone()?);
            }

            // Squeeze singleton: [n, tk, 1, inter] -> [n, tk, inter].
            let gs = gate_raw.shape();
            let gate_3d = gate_raw.reshape(&[gs[0], gs[1], gs[3]], device)?;
            let us = up_raw.shape();
            let up_3d = up_raw.reshape(&[us[0], us[1], us[3]], device)?;
            if let Some(captures) = probes.as_deref_mut() {
                captures.push(gate_3d.try_clone()?);
                captures.push(up_3d.try_clone()?);
            }
            (gate_3d, up_3d)
        };
        let gate = silu(&gate_3d, device)?;
        let gated = multiply(&gate, &up_3d, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(gate.try_clone()?);
            captures.push(gated.try_clone()?);
        }

        // Re-expand for down_proj: [n, tk, inter] -> [n, tk, 1, inter].
        let gd = expand_dims(&gated, -2, device)?;
        let out_raw = self
            .down_proj
            .gather_forward(&gd, expert_indices, false, device)?;
        let os = out_raw.shape();
        let out_3d = out_raw.reshape(&[os[0], os[1], os[3]], device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(out_raw.try_clone()?);
            captures.push(out_3d.try_clone()?);
        }

        // Scale by routing_weights: [n, tk, 1] * [n, tk, hidden].
        let rw = expand_dims(routing_weights, -1, device)?;
        let out_scaled = multiply(&out_3d, &rw, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(rw.try_clone()?);
            captures.push(out_scaled.try_clone()?);
        }
        let output = sum_axis(&out_scaled, 1, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(output.try_clone()?);
        }
        Ok(output)
    }

    /// Sorted-dispatch expert forward for the multi-token (prefill) case.
    ///
    /// Sorts the flattened `[n*tk]` expert indices ascending, gathers the
    /// matching x rows into expert-contiguous order, runs the three gathered
    /// quantized matmuls with `sorted_indices=true`, then scatters the result
    /// back to token order. Math is identical to the broadcast path; only the
    /// memory-access order into the expert weights changes.
    #[allow(
        clippy::indexing_slicing,
        reason = "bounds established by construction: index buffers sized from x/indices shapes"
    )]
    fn forward_sorted(
        &self,
        x: &Array,
        expert_indices: &Array,
        routing_weights: &Array,
        device: Device,
    ) -> Result<Array> {
        let s = expert_indices.shape();
        let n_tokens = s[0];
        let tk = s[1];
        let total = n_tokens * tk;
        let hidden = x.shape()[1];

        let flat_idx = expert_indices.reshape(&[total], device)?;
        let order = argsort(&flat_idx, device)?.astype(Dtype::I32, device)?;
        let inv_order = argsort(&order, device)?.astype(Dtype::I32, device)?;
        let sorted_idx = flat_idx.take(&order, 0, device)?;

        // token = order // tk; gather x rows -> [total, hidden].
        let tk_arr = scalar_f32(tk as f32).astype(Dtype::I32, device)?;
        let tok_of_order = floor_divide(&order, &tk_arr, device)?;
        let x_sorted = x.take(&tok_of_order, 0, device)?;

        // x [total, 1, hidden] aligns its leading dim with rhs_indices [total].
        let xe = expand_dims(&x_sorted, -2, device)?;

        let gate_raw = self
            .gate_proj
            .gather_forward(&xe, &sorted_idx, true, device)?; // [total, 1, inter]
        let up_raw = self
            .up_proj
            .gather_forward(&xe, &sorted_idx, true, device)?;

        let gs = gate_raw.shape();
        let gate_2d = gate_raw.reshape(&[gs[0], gs[2]], device)?; // [total, inter]
        let us = up_raw.shape();
        let up_2d = up_raw.reshape(&[us[0], us[2]], device)?;
        let gate = silu(&gate_2d, device)?;
        let gated = multiply(&gate, &up_2d, device)?;

        let gd = expand_dims(&gated, -2, device)?; // [total, 1, inter]
        let out_raw = self
            .down_proj
            .gather_forward(&gd, &sorted_idx, true, device)?; // [total, 1, hidden]
        let os = out_raw.shape();
        let out_2d = out_raw.reshape(&[os[0], os[2]], device)?; // [total, hidden]

        // Scatter back to token order, then [n, tk, hidden].
        let out_unsorted = out_2d.take(&inv_order, 0, device)?;
        let out_3d = out_unsorted.reshape(&[n_tokens, tk, hidden], device)?;

        let rw = expand_dims(routing_weights, -1, device)?;
        let out_scaled = multiply(&out_3d, &rw, device)?;
        sum_axis(&out_scaled, 1, device)
    }
}

#[allow(missing_debug_implementations)]
pub(super) struct SharedExpert {
    pub(super) gate_proj: Linear,
    pub(super) up_proj: Linear,
    pub(super) down_proj: Linear,
}

impl SharedExpert {
    pub(super) fn forward(&self, x: &Array, device: Device) -> Result<Array> {
        let gate = self.gate_proj.forward(x, device)?;
        let gate = silu(&gate, device)?;
        let up = self.up_proj.forward(x, device)?;
        let gated = multiply(&gate, &up, device)?;
        self.down_proj.forward(&gated, device)
    }
}

#[allow(missing_debug_implementations)]
pub(crate) struct SparseMoeBlock {
    pub(super) gate: Linear,
    pub(super) switch_mlp: SwitchMlp,
    pub(super) shared_expert: SharedExpert,
    pub(super) shared_expert_gate: Linear,
    /// Qwen4 reference uses row-invariant quantized projection for this scalar gate.
    pub(super) qwen4_row_invariant_shared_expert_gate: bool,
    pub(super) num_experts: usize,
    pub(super) top_k: usize,
    pub(super) norm_topk_prob: bool,
}

/// Build the shared sparse-MoE computation used by Qwen4's compatible SwiGLU
/// expert layout. Qwen4 owns tensor-name resolution and HC residual behavior;
/// this helper only reuses the proven router/expert math.
#[allow(
    clippy::too_many_arguments,
    reason = "Qwen4 MoE checkpoint exposes these independently quantized projections"
)]
#[allow(
    dead_code,
    reason = "Qwen4 loader will call this after its tensor resolver is added"
)]
pub(crate) fn qwen4_sparse_moe(
    gate: crate::layers::Linear,
    switch_gate_proj: crate::layers::Linear,
    switch_up_proj: crate::layers::Linear,
    switch_down_proj: crate::layers::Linear,
    shared_gate_proj: crate::layers::Linear,
    shared_up_proj: crate::layers::Linear,
    shared_down_proj: crate::layers::Linear,
    shared_expert_gate: crate::layers::Linear,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> Result<SparseMoeBlock> {
    use super::layers::qwen4_linear;
    Ok(SparseMoeBlock {
        gate: qwen4_linear(gate)?,
        switch_mlp: SwitchMlp {
            gate_proj: qwen4_linear(switch_gate_proj)?,
            up_proj: qwen4_linear(switch_up_proj)?,
            down_proj: qwen4_linear(switch_down_proj)?,
            qwen4_short_block_gate_up: true,
        },
        shared_expert: SharedExpert {
            gate_proj: qwen4_linear(shared_gate_proj)?,
            up_proj: qwen4_linear(shared_up_proj)?,
            down_proj: qwen4_linear(shared_down_proj)?,
        },
        shared_expert_gate: qwen4_linear(shared_expert_gate)?,
        qwen4_row_invariant_shared_expert_gate: true,
        num_experts,
        top_k,
        norm_topk_prob,
    })
}

impl SparseMoeBlock {
    /// x: [B, S, hidden] — block forward flattens to [n_tokens, hidden] internally.
    #[allow(
        clippy::indexing_slicing,
        reason = "bounds established by construction: buffer sized at init, loop indices bounded by slice length, or layer index validated before call"
    )]
    pub(crate) fn forward(&self, x: &Array, device: Device) -> Result<Array> {
        self.forward_with_probes(x, device, None)
    }

    pub(crate) fn forward_with_probes(
        &self,
        x: &Array,
        device: Device,
        mut probes: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        let sh = x.shape();
        let (batch, seq, hidden) = (sh[0], sh[1], sh[2]);
        let n_tokens = batch * seq;
        let ne = self.num_experts;
        let tk = self.top_k;

        let x_flat = x.reshape(&[n_tokens, hidden], device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(x_flat.try_clone()?);
        }

        // Task 10: MoE router debug span — captures per-step routing cost.
        let router_out = {
            let _router_span = tracing::debug_span!(
                "moe_router",
                num_active_experts = tk,
                routing_topk = tk,
                num_experts = ne,
            )
            .entered();

            // Routing: precise softmax(gate(x)), matching mlx-vlm Qwen3.5/4.
            let logits = self.gate.forward(&x_flat, device)?; // [n, num_experts]
            let gates = softmax_precise(&logits, -1, device)?; // [n, num_experts]
            if let Some(captures) = probes.as_deref_mut() {
                captures.push(logits.try_clone()?);
                captures.push(gates.try_clone()?);
            }

            // top-K via argpartition (O(N) vs argsort's O(N log N)) — matches
            // mlx-lm-turboquant qwen3_next.py:338:
            // inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
            // scores = mx.take_along_axis(gates, inds, axis=-1)
            let part_idx = argpartition(&gates, -(tk as i32), -1, device)?; // [n, num_experts]
            let expert_idx = part_idx.slice(
                &[0, (ne - tk) as i32],
                &[n_tokens, ne as i32],
                &[1, 1],
                device,
            )?; // [n, tk]
            let expert_idx_i32 = expert_idx.astype(Dtype::I32, device)?;
            if let Some(captures) = probes.as_deref_mut() {
                captures.push(expert_idx_i32.try_clone()?);
            }

            // Gather routing scores using take_along_axis — fewer ops than the
            // manual offsets+take dance (single kernel vs reshape+add+take+reshape).
            let mut scores = take_along_axis(&gates, &expert_idx_i32, -1, device)?;

            if self.norm_topk_prob {
                let s_sum = sum_axis(&scores, -1, device)?;
                let s_sum = s_sum.reshape(&[n_tokens, 1], device)?;
                scores = divide(&scores, &s_sum, device)?;
            }

            if let Some(captures) = probes.as_deref_mut() {
                captures.push(scores.try_clone()?);
            }
            (expert_idx_i32, scores)
        };
        let (expert_idx_i32, scores) = router_out;

        // Expert dispatch.
        let mut switch_probes = Vec::new();
        let capture_switch_probes = probes.is_some();
        let routed_out = if capture_switch_probes {
            self.switch_mlp.forward_with_probes(
                &x_flat,
                &expert_idx_i32,
                &scores,
                device,
                Some(&mut switch_probes),
            )?
        } else {
            self.switch_mlp
                .forward(&x_flat, &expert_idx_i32, &scores, device)?
        }; // [n, hidden]
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(routed_out.try_clone()?);
        }

        // Shared expert with sigmoid gate.
        let shared_out = self.shared_expert.forward(&x_flat, device)?; // [n, hidden]
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(shared_out.try_clone()?);
        }
        let sg = if self.qwen4_row_invariant_shared_expert_gate {
            // The row-invariant projection needs a rank-3 `[B, S, H]` input; the
            // flattened `[n, H]` activations would silently fall back to the
            // batched qmm path (different reduction order once n >= 32).
            let x3 = x_flat.reshape(&[1, n_tokens, hidden], device)?;
            let out = self
                .shared_expert_gate
                .forward_qwen4_row_invariant(&x3, device)?;
            let out_dim = out.shape().last().copied().unwrap_or(1);
            out.reshape(&[n_tokens, out_dim], device)?
        } else {
            self.shared_expert_gate.forward(&x_flat, device)?
        }; // [n, 1]
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(sg.try_clone()?);
        }
        let sg = sigmoid(&sg, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(sg.try_clone()?);
        }
        let shared_gated = multiply(&sg, &shared_out, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(shared_gated.try_clone()?);
        }

        let combined = add(&routed_out, &shared_gated, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(combined.try_clone()?);
        }
        let output = combined.reshape(&[batch, seq, hidden], device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.extend(switch_probes);
        }
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// Dense SwiGLU MLP (PARO dense variant)
// ---------------------------------------------------------------------------

/// Dense gate-up-down SwiGLU FFN.
///
/// Used by `Qwen3_5ForConditionalGeneration` (e.g. z-lab PARO 27B).
/// Identical feed-forward structure to the shared expert in `SparseMoeBlock`
/// but without the MoE routing overhead.
#[allow(missing_debug_implementations)]
pub(super) struct DenseMlp {
    pub(super) gate_proj: Linear,
    pub(super) up_proj: Linear,
    pub(super) down_proj: Linear,
}

impl DenseMlp {
    pub(super) fn forward(&self, x: &Array, device: Device) -> Result<Array> {
        let gate = self.gate_proj.forward(x, device)?;
        let gate = silu(&gate, device)?;
        let up = self.up_proj.forward(x, device)?;
        let gated = multiply(&gate, &up, device)?;
        self.down_proj.forward(&gated, device)
    }
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod moe_tests;
