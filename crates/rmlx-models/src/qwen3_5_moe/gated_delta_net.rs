// unsafe_code: mlx-rs Array zero-copy view — slice::from_raw_parts byte-reinterpret for Array::from_bytes
#![allow(unsafe_code)]

//! GatedDeltaNet block — real per-step recurrence (matches mlx-lm gated_delta_ops).
//!
//! Algorithm (per timestep t, state shape [B, Hv, Dv, Dk]):
//! beta = sigmoid(b) # [B, T, Hv]
//! g = exp(-exp(A_log) * softplus(a + dt_bias)) # [B, T, Hv]
//! for t in 0..T:
//! decay = g[:, t][..., None, None] # [B, Hv, 1, 1]
//! state = state * decay
//! kv_mem = (state * k_t[..., None, :]).sum(-1) # [B, Hv, Dv]
//! delta = (v_t - kv_mem) * beta_t[..., None] # [B, Hv, Dv]
//! state = state + k_t[..., None, :] * delta[..., None]
//! y_t = (state * q_t[..., None, :]).sum(-1) # [B, Hv, Dv]
//! y = stack(ys, axis=1) # [B, T, Hv, Dv]
//!
//! q/k/v come from conv1d(in_proj_qkv(x)) split + per-head RMSNorm + scale.
//! Final output: out_proj(silu(z) * rms_norm(y, norm_weight)).
//!
//! Reference: mlx-lm 0.31 mlx_lm/models/gated_delta.py::gated_delta_ops.

use rmlx_core::error::Result;
use rmlx_mlx::{
    add, concatenate, conv1d, exp, multiply, rms_norm, sigmoid, silu, Array, Device, Dtype,
};

use rmlx_kv_quant::{GdnTapeSegment, LinearAttnCache};

use super::layers::Linear;

#[allow(missing_debug_implementations)]
pub(crate) struct GatedDeltaNet {
    pub(super) in_proj_qkv: Linear,
    pub(super) in_proj_z: Linear,
    pub(super) in_proj_b: Linear,
    pub(super) in_proj_a: Linear,
    pub(super) conv1d_weight: Array, // [conv_dim, kernel_size, 1]
    pub(super) norm_weight: Array,   // RMSNormGated weight [head_v_dim]
    /// Raw A_log in f32. Its exponential must run on the forward device:
    /// precomputing on CPU changes exp rounding, and recurrent drift amplifies it.
    pub(super) a_log_f32: Array, // [1, 1, num_v_heads] f32
    pub(super) dt_bias_3d: Array,    // [1, 1, num_v_heads] in input dtype
    /// Pre-computed `inv_scale^2 = head_k_dim^-1` scalar in input dtype.
    /// Used to scale q after rms_norm. Saves a per-step scalar_f32+astype.
    pub(super) inv_scale_sq_arr: Array,
    /// Pre-computed `inv_scale = head_k_dim^-0.5` scalar in input dtype.
    pub(super) inv_scale_arr: Array,
    pub(super) out_proj: Linear,
    pub(super) num_k_heads: usize,
    pub(super) num_v_heads: usize,
    pub(super) head_k_dim: usize,
    pub(super) head_v_dim: usize,
    pub(super) key_dim: usize,   // num_k_heads * head_k_dim
    pub(super) value_dim: usize, // num_v_heads * head_v_dim
    pub(super) eps: f32,
    pub(super) qk_normalization: QkNormalization,
    pub(super) output_gate: OutputGate,
}

#[derive(Clone, Copy)]
pub(super) enum QkNormalization {
    Qwen35Rms,
    Qwen4L2,
}

#[derive(Clone, Copy)]
pub(super) enum OutputGate {
    Silu,
    Sigmoid,
}

/// Match mlx.nn.softplus: a native logaddexp, not separate low-precision
/// exp/log1p nodes (which add rounding points and overflow for large inputs).
fn softplus(x: &Array, device: Device) -> Result<Array> {
    let zero = rmlx_mlx::scalar_f32(0.0).astype(x.dtype(), device)?;
    rmlx_mlx::logaddexp(x, &zero, device)
}

/// Reference decay: exp(-exp(A_log.f32) * logaddexp(a + dt_bias, 0)).
fn decay_gate(a_log: &Array, a: &Array, bias: &Array, device: Device) -> Result<Array> {
    let sum = add(a, bias, device)?;
    let sp = softplus(&sum, device)?;
    let exp_a = exp(a_log, device)?;
    let product = multiply(&exp_a, &sp, device)?;
    exp(&rmlx_mlx::negative(&product, device)?, device)
}

/// Match precise_swiglu: round the f32 gate/product only at the final output.
fn precise_gate(
    normed: &Array,
    gate: &Array,
    output_dtype: Dtype,
    activation: OutputGate,
    device: Device,
) -> Result<Array> {
    let gate = gate.astype(Dtype::F32, device)?;
    let gate = match activation {
        OutputGate::Silu => silu(&gate, device)?,
        OutputGate::Sigmoid => sigmoid(&gate, device)?,
    };
    let norm = normed.astype(Dtype::F32, device)?;
    multiply(&norm, &gate, device)?.astype(output_dtype, device)
}

/// Fold L2-normalization's epsilon into RMSNorm before applying the reference
/// head scales. RMSNorm divides the squared sum by D, so its epsilon must also
/// be divided by D (mlx-lm `gated_delta.normalize_qk`). Keeping 1e-6 unchanged
/// changes small-magnitude Q/K values, particularly after the SiLU convolution.
fn normalize_qk_rms(
    q: &Array,
    k: &Array,
    head_dim: usize,
    device: Device,
) -> Result<(Array, Array)> {
    let rms_eps = 1e-6 / head_dim as f32;
    Ok((
        rms_norm(q, None, rms_eps, device)?,
        rms_norm(k, None, rms_eps, device)?,
    ))
}

/// Qwen4-Exp GDN's gated RMSNorm uses the checkpoint gamma directly. This
/// differs from Qwen4 hyper-connection RMSNorm, whose weights are zero-centered
/// and therefore require adding one at use time.
fn qwen4_gated_norm_scale(weight: &Array, _device: Device) -> Result<Array> {
    weight.try_clone()
}

fn normalize_qk_qwen4(q: &Array, k: &Array, device: Device) -> Result<(Array, Array)> {
    fn l2_norm(x: &Array, device: Device) -> Result<Array> {
        let sq = multiply(x, x, device)?;
        let sum = rmlx_mlx::sum_axis_keepdims(&sq, -1, device)?;
        let eps = Array::from_f32_slice(&[1e-6], &[])?.astype(sum.dtype(), device)?;
        let inv_denom = rmlx_mlx::rsqrt(&add(&sum, &eps, device)?, device)?;
        multiply(x, &inv_denom, device)
    }
    Ok((l2_norm(q, device)?, l2_norm(k, device)?))
}

#[cfg(test)]
#[path = "gated_delta_net_tests.rs"]
mod gated_delta_net_tests;

impl GatedDeltaNet {
    /// Build the shared Qwen3.5-proven GDN kernel path for Qwen4-Exp.
    ///
    /// Qwen4 uses the same gated-delta recurrence and projection tensor shapes;
    /// its distinct residual/attention schedule is handled by the Qwen4 decoder.
    #[allow(
        clippy::too_many_arguments,
        reason = "GDN layer construction follows the checkpoint's named projection/state tensors"
    )]
    #[allow(dead_code, reason = "used when Qwen4 decoder loader is connected")]
    pub(crate) fn from_qwen4_parts(
        in_proj_qkv: crate::layers::Linear,
        in_proj_z: crate::layers::Linear,
        in_proj_b: crate::layers::Linear,
        in_proj_a: crate::layers::Linear,
        conv1d_weight: Array,
        norm_weight: Array,
        a_log: &Array,
        dt_bias: &Array,
        out_proj: crate::layers::Linear,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        eps: f32,
        activation: &str,
    ) -> Result<Self> {
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let hv = num_v_heads as i32;
        let a_log_f32 = a_log
            .reshape(&[1, 1, hv], Device::Cpu)?
            .astype(Dtype::F32, Device::Cpu)?;
        a_log_f32.eval()?;
        let dt_bias_3d = dt_bias.reshape(&[1, 1, hv], Device::Cpu)?;
        dt_bias_3d.eval()?;
        let inv_scale = (head_k_dim as f32).powf(-0.5);
        let inv_scale_sq_arr =
            rmlx_mlx::scalar_f32(inv_scale * inv_scale).astype(Dtype::Bf16, Device::Cpu)?;
        inv_scale_sq_arr.eval()?;
        let inv_scale_arr = rmlx_mlx::scalar_f32(inv_scale).astype(Dtype::Bf16, Device::Cpu)?;
        inv_scale_arr.eval()?;

        Ok(Self {
            in_proj_qkv: super::layers::qwen4_linear(in_proj_qkv)?,
            in_proj_z: super::layers::qwen4_linear(in_proj_z)?,
            in_proj_b: super::layers::qwen4_linear(in_proj_b)?,
            in_proj_a: super::layers::qwen4_linear(in_proj_a)?,
            conv1d_weight: crate::load_util::bf16_param(conv1d_weight)?,
            // Qwen4 GDN gated RMSNorm uses the checkpoint gamma directly;
            // this is distinct from the zero-centered HC norm weights.
            norm_weight: qwen4_gated_norm_scale(
                &crate::load_util::bf16_param(norm_weight)?,
                Device::Cpu,
            )?,
            a_log_f32,
            dt_bias_3d,
            inv_scale_sq_arr,
            inv_scale_arr,
            out_proj: super::layers::qwen4_linear(out_proj)?,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            key_dim,
            value_dim,
            eps,
            qk_normalization: QkNormalization::Qwen4L2,
            output_gate: if activation == "sigmoid" {
                OutputGate::Sigmoid
            } else {
                OutputGate::Silu
            },
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one fused GDN forward keeps projection, recurrent state, cache update, and output-gate order visible together"
    )]
    #[allow(
        clippy::expect_used,
        reason = "structural invariant: value present by construction in calling context; .expect() message documents the invariant"
    )]
    #[allow(
        clippy::indexing_slicing,
        reason = "bounds established by construction: buffer sized at init, loop indices bounded by slice length, or layer index validated before call"
    )]
    pub(crate) fn forward(
        &self,
        x: &Array,
        cache: Option<&mut LinearAttnCache>,
        device: Device,
    ) -> Result<Array> {
        self.forward_with_probes(x, cache, device, None)
    }

    pub(crate) fn forward_with_probes(
        &self,
        x: &Array,
        cache: Option<&mut LinearAttnCache>,
        device: Device,
        mut probes: Option<&mut Vec<Array>>,
    ) -> Result<Array> {
        let s = x.shape();
        let batch = s[0];
        let seq = s[1];
        let bs = batch as usize;
        let ts = seq as usize;
        let hv = self.num_v_heads;
        let hk = self.num_k_heads;
        let dk = self.head_k_dim;
        let dv = self.head_v_dim;
        let qk_repeat = (hv / hk) as i32; // 32/16 = 2

        // ── Projections ───────────────────────────────────────────────────
        // qkv: [B, S, key_dim*2 + value_dim]
        let qkv = self.in_proj_qkv.forward(x, device)?;
        // z: [B, S, value_dim]
        let z = self.in_proj_z.forward(x, device)?;
        // b, a: [B, S, num_v_heads]
        let (b_proj, a_proj) = match self.qk_normalization {
            QkNormalization::Qwen4L2 => (
                self.in_proj_b.forward_qwen4_row_invariant(x, device)?,
                self.in_proj_a.forward_qwen4_row_invariant(x, device)?,
            ),
            QkNormalization::Qwen35Rms => (
                self.in_proj_b.forward(x, device)?,
                self.in_proj_a.forward(x, device)?,
            ),
        };
        if let Some(captures) = probes.as_deref_mut() {
            captures.extend([
                qkv.try_clone()?,
                z.try_clone()?,
                b_proj.try_clone()?,
                a_proj.try_clone()?,
            ]);
        }

        // ── Depthwise conv1d on qkv ───────────────────────────────────────
        // conv1d_weight shape: [conv_dim, kernel, 1] (MLX depthwise layout).
        let w_shape = self.conv1d_weight.shape();
        let kernel = w_shape[1] as usize;
        let conv_dim = self.key_dim * 2 + self.value_dim;

        // Conv tail prefix: either the cached `(kernel-1)` last tokens of the
        // previous call's conv input, or zeros for a fresh prefill.
        // mlx-lm reference: `conv_input = mx.concatenate([conv_state, qkv], axis=1)`.
        let pad = kernel - 1;
        let prev_conv_state: Option<Array> = cache.as_ref().and_then(|c| {
            c.conv_state
                .as_ref()
                .map(|a| a.try_clone().expect("clone conv_state"))
        });
        let conv_prefix = if let Some(arr) = prev_conv_state {
            arr
        } else {
            let pad_size = bs * pad * conv_dim;
            let pad_data = vec![0.0_f32; pad_size];
            let pad_bytes = unsafe {
                std::slice::from_raw_parts(pad_data.as_ptr().cast::<u8>(), pad_data.len() * 4)
            };
            let pad_arr =
                Array::from_bytes(pad_bytes, &[batch, pad as i32, conv_dim as i32], Dtype::F32)?;
            pad_arr.astype(qkv.dtype(), device)?
        };
        let qkv_padded = concatenate(&[&conv_prefix, &qkv], 1, device)?;

        // Native MLX depthwise conv1d — replaces the kernel-step manual loop
        // (was kernel * 3 ops per call: slice + mul + add). groups=conv_dim
        // makes this depthwise; weight layout [conv_dim, kernel, 1] is the
        // MLX-native layout (the loader doesn't transpose it).
        let conv_raw = conv1d(
            &qkv_padded,
            &self.conv1d_weight,
            1,
            0,
            1,
            conv_dim as i32,
            device,
        )?;
        let conv_out = silu(&conv_raw, device)?; // [B, S, conv_dim]
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(conv_raw.try_clone()?);
            captures.push(conv_out.try_clone()?);
        }

        // ── Split into q, k, v ────────────────────────────────────────────
        let kd_total = self.key_dim as i32; // num_k_heads * head_k_dim
        let vd_total = self.value_dim as i32;
        let q_flat = conv_out.slice(&[0, 0, 0], &[batch, seq, kd_total], &[1, 1, 1], device)?;
        let k_flat = conv_out.slice(
            &[0, 0, kd_total],
            &[batch, seq, kd_total * 2],
            &[1, 1, 1],
            device,
        )?;
        let v_flat = conv_out.slice(
            &[0, 0, kd_total * 2],
            &[batch, seq, kd_total * 2 + vd_total],
            &[1, 1, 1],
            device,
        )?;

        let q4 = q_flat.reshape(&[batch, seq, hk as i32, dk as i32], device)?;
        let k4 = k_flat.reshape(&[batch, seq, hk as i32, dk as i32], device)?;
        let v4 = v_flat.reshape(&[batch, seq, hv as i32, dv as i32], device)?;

        // ── q/k RMSNorm + per-head scaling ────────────────────────────────
        // Reference scales are applied below; the RMSNorm epsilon includes
        // the inverse head dimension, for both prefill and cached decode.
        let (q4_scaled_full, k4_scaled_full) = match self.qk_normalization {
            QkNormalization::Qwen35Rms => {
                let (q4, k4) = normalize_qk_rms(&q4, &k4, dk, device)?;
                (
                    multiply(&q4, &self.inv_scale_sq_arr, device)?,
                    multiply(&k4, &self.inv_scale_arr, device)?,
                )
            }
            QkNormalization::Qwen4L2 => {
                let (q4, k4) = normalize_qk_qwen4(&q4, &k4, device)?;
                (multiply(&q4, &self.inv_scale_arr, device)?, k4)
            }
        };
        // q4_scaled_full / k4_scaled_full shape: [B, S, num_k_heads, head_k_dim]
        if let Some(captures) = probes.as_deref_mut() {
            captures.extend([
                q4_scaled_full.try_clone()?,
                k4_scaled_full.try_clone()?,
                v4.try_clone()?,
            ]);
        }
        // (UN-repeated; the GPU kernel
        // does the GQA repeat internally
        // via hk_idx = hv_idx / (Hv/Hk)).
        // v4 shape: [B, S, num_v_heads, head_v_dim]

        // ── Compute g and beta ────────────────────────────────────────────
        // beta = sigmoid(b_proj) # [B, S, Hv] (model dtype)
        // g = exp(-exp(A_log.astype(f32)) * softplus(a_proj + dt_bias)) # [B, S, Hv] f32
        //
        // Match mlx-lm `compute_g` exactly: A_log is cast to f32 BEFORE the
        // outer exp, so the exp/multiply/exp pipeline runs in f32. Doing the
        // exp in bf16 (as the previous ops-loop did) loses precision and
        // contributed to drift versus mlx-lm's kernel path.
        let beta_full = sigmoid(&b_proj, device)?;

        // Match mlx-lm's native softplus and device-local f32 exponential.
        let g_full = decay_gate(&self.a_log_f32, &a_proj, &self.dt_bias_3d, device)?;

        // ── Recurrent state (carries across decode steps via the cache) ───
        // state shape: [B, Hv, Dv, Dk] f32 (matches mlx-lm dtype).
        let state_in = match cache.as_ref().and_then(|c| c.delta_state.as_ref()) {
            Some(prev) => prev.try_clone()?,
            None => rmlx_mlx::zeros(
                &[batch, hv as i32, dv as i32, dk as i32],
                Dtype::F32,
                device,
            )?,
        };

        // ── Recurrence dispatch ───────────────────────────────────────────
        // Always the sequential MSL kernel `gated_delta_step_gpu`, for both
        // decode (T=1) and prefill (T=chunk). It is a byte-for-byte port of
        // mlx-lm 0.31's `gated_delta_kernel`, which mlx-lm itself uses for the
        // whole prompt (`use_kernel=True` default): the `for t in 0..T` loop
        // runs inside one Metal dispatch with the recurrent state in registers
        // while the `B*Hv*Dv*32` threads supply the parallelism. The
        // per-timestep loop is sequential WITHIN a thread, but the GPU hides
        // that latency across heads/dims — so a single dispatch over a large T
        // beats both small chunks (more dispatches) and the ops-graph path
        // (`gated_delta_prefill_ops`), whose Rust per-step graph build explodes
        // to ~184K–1.47M lazy nodes at T=256..2048.
        //
        // Chaining the kernel across prefill chunks is numerically exact: the
        // f32 `state_in`→`state_out` carries between calls, so chunked prefill
        // equals a single full-prompt call, and the prefill→decode handoff now
        // shares one reduction order (decode already used this kernel).
        let g_f32 = if g_full.dtype() == Dtype::F32 {
            g_full
        } else {
            g_full.astype(Dtype::F32, device)?
        };

        // Unify q/k/v/beta to a single dtype before the kernel — MLX affine
        // INT4 matmul returns the input dtype but scalar Bf16 multiplications
        // can silently promote to F32. Use v4's dtype as ground truth.
        let target_dtype = v4.dtype();
        let q4_scaled_full = if q4_scaled_full.dtype() == target_dtype {
            q4_scaled_full
        } else {
            q4_scaled_full.astype(target_dtype, device)?
        };
        let k4_scaled_full = if k4_scaled_full.dtype() == target_dtype {
            k4_scaled_full
        } else {
            k4_scaled_full.astype(target_dtype, device)?
        };
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(beta_full.try_clone()?);
            captures.push(g_f32.try_clone()?);
        }
        let beta_full = if beta_full.dtype() == target_dtype {
            beta_full
        } else {
            beta_full.astype(target_dtype, device)?
        };
        let (y_bf16, state_out) = crate::gated_delta_msl::gated_delta_step_gpu(
            &q4_scaled_full,
            &k4_scaled_full,
            &v4,
            &g_f32,
            &beta_full,
            &state_in,
            device,
        )?;

        if let Some(captures) = probes.as_deref_mut() {
            captures.push(y_bf16.try_clone()?);
        }

        // ── Persist recurrent state + conv tail into the cache ────────────
        // mlx-lm reference: `cache[1] = state` and
        // `cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])`.
        if let Some(c) = cache {
            // A speculative round arms this so a partly-accepted round can be
            // rolled back by refolding the accepted prefix through the kernel
            // alone. Every array here was built above; recording them copies
            // nothing. See `GdnTape`.
            if let Some(tape) = c.tape.as_mut() {
                tape.push(
                    &state_in,
                    GdnTapeSegment {
                        q: q4_scaled_full.try_clone()?,
                        k: k4_scaled_full.try_clone()?,
                        v: v4.try_clone()?,
                        g: g_f32.try_clone()?,
                        beta: beta_full.try_clone()?,
                        conv_input: qkv_padded.try_clone()?,
                        len: ts,
                    },
                )?;
            }
            c.delta_state = Some(state_out);

            // Save the last (kernel-1) tokens of qkv_padded as the new
            // conv_state for the next call. mlx-lm uses `mx.contiguous(...)`
            // — slice() in mlx-c also produces a contiguous result here.
            let total_len = (pad + ts) as i32;
            let tail = qkv_padded.slice(
                &[0, total_len - pad as i32, 0],
                &[batch, total_len, conv_dim as i32],
                &[1, 1, 1],
                device,
            )?;
            c.conv_state = Some(tail);
        }
        // Suppress unused warnings when ts/qk_repeat aren't otherwise referenced
        // after the kernel call subsumes the per-step loop.
        let _ = (ts, qk_repeat);

        // ── RMSNormGated + out_proj ───────────────────────────────────────
        // norm: y -> rms_norm(y, norm_weight, eps), then * silu(z).
        let z_heads = z.reshape(&[batch, seq, hv as i32, dv as i32], device)?;
        let y_normed = rms_norm(&y_bf16, Some(&self.norm_weight), self.eps, device)?;
        let gated = precise_gate(
            &y_normed,
            &z_heads,
            y_bf16.dtype(),
            self.output_gate,
            device,
        )?;
        let gated_flat = gated.reshape(&[batch, seq, vd_total], device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(y_normed.try_clone()?);
            captures.push(gated_flat.try_clone()?);
        }
        let output = self.out_proj.forward(&gated_flat, device)?;
        if let Some(captures) = probes.as_deref_mut() {
            captures.push(output.try_clone()?);
        }
        Ok(output)
    }
}
