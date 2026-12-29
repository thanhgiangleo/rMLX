//! Full-Attention (Qwen3Next style).
//!
//! q_proj output = n_heads * head_dim * 2; first half = queries, second half = gate.
//! gate is sigmoid-applied and multiplies the attention output before o_proj.
//! q/k have per-head RMSNorm. Partial RoPE (rope_dims << head_dim).

use rmlx_core::error::Result;
use rmlx_mlx::{multiply, rope, scaled_dot_product_attention, sigmoid, Array, Device};

use rmlx_kv_quant::KvCache;

use super::layers::{qk_norm_fused, repeat_kv, Linear, RmsNorm};

#[allow(missing_debug_implementations)]
pub(crate) struct FullAttention {
    pub(super) q_proj: Linear,
    pub(super) k_proj: Linear,
    pub(super) v_proj: Linear,
    pub(super) o_proj: Linear,
    pub(super) q_norm: RmsNorm,
    pub(super) k_norm: RmsNorm,
    pub(super) n_heads: usize,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) scale: f32,
    pub(super) rope_theta: f32,
    pub(super) rope_dims: usize,
}

impl FullAttention {
    /// Construct attention from already adapted Qwen-family linears and norm
    /// weights. Qwen4 callers pass the effective `(1 + checkpoint_weight)`
    /// vectors because its checkpoint RMSNorm weights are zero-centered.
    #[allow(
        clippy::too_many_arguments,
        reason = "constructs the complete attention tensor contract"
    )]
    #[allow(dead_code, reason = "used by the native Qwen4 QSA decoder wiring")]
    pub(crate) fn from_parts(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        q_norm_weight: Array,
        k_norm_weight: Array,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        rope_theta: f32,
        rope_dims: usize,
        rms_norm_eps: f32,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: RmsNorm {
                weight: q_norm_weight,
                eps: rms_norm_eps,
            },
            k_norm: RmsNorm {
                weight: k_norm_weight,
                eps: rms_norm_eps,
            },
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            rope_theta,
            rope_dims,
        }
    }

    #[allow(
        clippy::indexing_slicing,
        reason = "bounds established by construction: buffer sized at init, loop indices bounded by slice length, or layer index validated before call"
    )]
    pub(super) fn forward(
        &self,
        x: &Array,
        offset: i32,
        cache: Option<&mut KvCache>,
        prebuilt_mask: Option<&Array>,
        device: Device,
    ) -> Result<Array> {
        self.forward_with_mask_mode(x, offset, cache, prebuilt_mask, false, device)
    }

    /// Qwen4 QSA supplies a boolean sparse mask even for single-token decode,
    /// where the ordinary causal fast path would otherwise ignore the mask.
    pub(crate) fn forward_qsa(
        &self,
        x: &Array,
        offset: i32,
        cache: Option<&mut KvCache>,
        qsa_mask: &Array,
        device: Device,
    ) -> Result<Array> {
        let additive_mask = crate::qwen4_exp::mask_to_additive(qsa_mask, x.dtype(), device)?;
        self.forward_with_mask_mode(x, offset, cache, Some(&additive_mask), true, device)
    }

    /// Project `x` to roped queries `[B,H,S,D]`, keys/values `[B,Hkv,S,D]`,
    /// and the output gate `[B,S,H*D]`. Shared by the dense-mask and the
    /// indexed-sparse QSA paths so both see bit-identical Q/K/V.
    #[allow(
        clippy::indexing_slicing,
        reason = "attention inputs are rank-3 model activations validated by the caller"
    )]
    fn project_qkv(
        &self,
        x: &Array,
        offset: i32,
        device: Device,
    ) -> Result<(Array, Array, Array, Array)> {
        let s = x.shape();
        let batch = s[0];
        let seq = s[1];

        // q_proj: [B, S, n_heads * head_dim * 2]
        let q_proj_out = self.q_proj.forward(x, device)?;
        // Reshape to [B, S, n_heads, head_dim * 2] then split on last dim via slice.
        let q_full = q_proj_out.reshape(
            &[batch, seq, self.n_heads as i32, (self.head_dim * 2) as i32],
            device,
        )?;
        let hd = self.head_dim as i32;
        let nh = self.n_heads as i32;
        let queries = q_full.slice(&[0, 0, 0, 0], &[batch, seq, nh, hd], &[1, 1, 1, 1], device)?; // [B, S, n_heads, head_dim]
        let gate_heads = q_full.slice(
            &[0, 0, 0, hd],
            &[batch, seq, nh, hd * 2],
            &[1, 1, 1, 1],
            device,
        )?; // [B, S, n_heads, head_dim]
            // gate: [B, S, n_heads * head_dim] for broadcasting later.
        let gate =
            gate_heads.reshape(&[batch, seq, (self.n_heads * self.head_dim) as i32], device)?;

        // K, V.
        let k = self.k_proj.forward(x, device)?;
        let k = k.reshape(
            &[batch, seq, self.n_kv_heads as i32, self.head_dim as i32],
            device,
        )?;
        let v = self.v_proj.forward(x, device)?;
        let v = v.reshape(
            &[batch, seq, self.n_kv_heads as i32, self.head_dim as i32],
            device,
        )?;

        // q_norm on queries [B, S, n_heads, head_dim]; k_norm on k.
        let (queries, k) = if self.q_norm.weight.dtype() == rmlx_mlx::Dtype::F32 {
            // Qwen4: reference `_qwen4_rms_norm` computes the whole norm in F32
            // (square/mean/rsqrt, gamma = 1 + w in F32) and casts once at the end.
            (
                f32_rms_norm(&queries, &self.q_norm.weight, self.q_norm.eps, device)?,
                f32_rms_norm(&k, &self.k_norm.weight, self.k_norm.eps, device)?,
            )
        } else {
            // Fuse the two rms_norm dispatches into one compiled program.
            qk_norm_fused(
                &queries,
                &k,
                &self.q_norm.weight,
                &self.k_norm.weight,
                self.q_norm.eps,
                device,
            )?
        };

        // Transpose to [B, H, S, D].
        let queries = queries.transpose(&[0, 2, 1, 3], device)?;
        let k = k.transpose(&[0, 2, 1, 3], device)?;
        let v = v.transpose(&[0, 2, 1, 3], device)?;

        // Partial RoPE.
        let dims = self.rope_dims as i32;
        let (queries, k) = if self.q_norm.weight.dtype() == rmlx_mlx::Dtype::F32
            && device == Device::Gpu
            && matches!(
                queries.dtype(),
                rmlx_mlx::Dtype::Bf16 | rmlx_mlx::Dtype::F16
            ) {
            // Qwen4: reference rotates with its own F32 MRoPE kernel (text-only
            // positions), not `fast::rope`; see qwen4_exp/rope_kernel.rs.
            (
                crate::qwen4_exp::qwen4_text_rope(
                    &queries,
                    dims,
                    self.rope_theta,
                    offset,
                    1,
                    device,
                )?,
                crate::qwen4_exp::qwen4_text_rope(&k, dims, self.rope_theta, offset, 1, device)?,
            )
        } else {
            (
                rope(&queries, dims, false, self.rope_theta, 1.0, offset, device)?,
                rope(&k, dims, false, self.rope_theta, 1.0, offset, device)?,
            )
        };

        Ok((queries, k, v, gate))
    }

    /// Whether the indexed sparse QSA kernel can run this projection
    /// (bf16/f16 activations, GPU, head width a multiple of 32).
    pub(crate) fn sparse_kernel_supported(&self, x: &Array, device: Device) -> bool {
        device == Device::Gpu
            && matches!(x.dtype(), rmlx_mlx::Dtype::Bf16 | rmlx_mlx::Dtype::F16)
            && self.n_kv_heads > 0
            && self.n_heads % self.n_kv_heads == 0
            && self.head_dim % 32 == 0
    }

    /// Qwen4 QSA indexed-sparse prefill (`q_len > 1`): attend only the blocks
    /// chosen by the indexer plus the incomplete tail, through the ported
    /// reference kernel. Mirrors the reference's `INDEXED_SPARSE_PREFILL` plan.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the kernel contract: x, offset, cache, blocks, ends, block size"
    )]
    pub(crate) fn forward_qsa_sparse(
        &self,
        x: &Array,
        offset: i32,
        cache: Option<&mut KvCache>,
        selected_blocks: &Array,
        query_ends: &Array,
        block_size: usize,
        device: Device,
    ) -> Result<Array> {
        let s = x.shape();
        let (batch, seq) = (s[0], s[1]);
        let (queries, k, v, gate) = self.project_qkv(x, offset, device)?;
        let (k_full, v_full) = match cache {
            Some(c) => c.update(&k, &v, device)?,
            None => (k, v),
        };
        let attn = crate::qwen4_exp::qsa_sparse_attention(
            &queries,
            &k_full,
            &v_full,
            selected_blocks,
            query_ends,
            self.scale,
            block_size,
            device,
        )?;
        let attn = attn.transpose(&[0, 2, 1, 3], device)?;
        let attn = attn.reshape(&[batch, seq, (self.n_heads * self.head_dim) as i32], device)?;
        let gate_sig = sigmoid(&gate, device)?;
        let attn_gated = multiply(&attn, &gate_sig, device)?;
        self.o_proj.forward(&attn_gated, device)
    }

    #[allow(
        clippy::indexing_slicing,
        reason = "attention inputs are rank-3 model activations validated by the caller"
    )]
    fn forward_with_mask_mode(
        &self,
        x: &Array,
        offset: i32,
        cache: Option<&mut KvCache>,
        prebuilt_mask: Option<&Array>,
        force_array_mask: bool,
        device: Device,
    ) -> Result<Array> {
        let s = x.shape();
        let batch = s[0];
        let seq = s[1];
        let (queries, k, v, gate) = self.project_qkv(x, offset, device)?;

        // GQA: MLX's fast SDPA kernel handles head broadcasting natively when
        // n_q_heads % n_kv_heads == 0. Skip the manual repeat_kv expand to
        // avoid a broadcast+reshape that materialises the repeated cache.
        let _ = repeat_kv;
        let mask_mode = if force_array_mask {
            "array"
        } else {
            crate::layers::pick_attn_mask_mode(offset, seq)
        };
        // Mask sharing across layers: caller (forward_arr) builds the array
        // mask once per chunk and threads it down; FullAttention only
        // builds its own as a fallback. 60→6 mask constructions for a
        // 7-chunk, 10-FA-layer prefill.
        let owned_mask: Option<Array> = if mask_mode == "array" && prebuilt_mask.is_none() {
            Some(crate::layers::build_chunked_prefill_mask(
                offset, seq, device,
            )?)
        } else {
            None
        };
        // MLX SDPA requires mask dtype to be promotable to Q/K/V dtype.
        // The prebuilt mask is Bf16 (built for Bf16 models); for F16 models
        // (e.g. PARO INT4 affine), cast the mask to F16 to match.
        let q_dtype = queries.dtype();
        let mask_owned: Option<Array> = if mask_mode == "array" {
            let raw = prebuilt_mask.or(owned_mask.as_ref());
            match raw {
                Some(m) if m.dtype() != q_dtype => Some(m.astype(q_dtype, device)?),
                _ => None,
            }
        } else {
            None
        };
        // Final mask reference: prefer cast copy, then owned, then prebuilt.
        let additive_mask = if mask_mode == "array" {
            mask_owned
                .as_ref()
                .or(prebuilt_mask)
                .or(owned_mask.as_ref())
        } else {
            None
        };

        // Route through `KvCache::update_and_sdpa` —
        // the universal wrapper that fuses cache update + SDPA and dispatches
        // to the Mixed, K8V4-flash, or legacy path based on quant type.
        // No cross-layer KV sharing in Qwen3.5MoE, so the `_shared_source`
        // sibling is not needed.
        let attn = if let Some(c) = cache {
            c.update_and_sdpa(
                &queries,
                &k,
                &v,
                self.scale,
                mask_mode,
                additive_mask,
                device,
            )?
        } else {
            scaled_dot_product_attention(
                &queries,
                &k,
                &v,
                self.scale,
                mask_mode,
                additive_mask,
                device,
            )?
        };
        // [B, H, S, D] -> [B, S, H*D]
        let attn = attn.transpose(&[0, 2, 1, 3], device)?;
        let attn = attn.reshape(&[batch, seq, (self.n_heads * self.head_dim) as i32], device)?;

        // Apply sigmoid gate: attn * sigmoid(gate).
        let gate_sig = sigmoid(&gate, device)?;
        let attn_gated = multiply(&attn, &gate_sig, device)?;

        self.o_proj.forward(&attn_gated, device)
    }
}

/// RMSNorm computed entirely in F32 with an F32 gamma, cast once to the input
/// dtype. Matches mlx_vlm `Qwen4ExpRMSNorm` bit-for-bit in op order.
pub(crate) fn f32_rms_norm(
    x: &Array,
    gamma_f32: &Array,
    eps: f32,
    device: Device,
) -> Result<Array> {
    use rmlx_mlx::{add, divide, rsqrt, scalar_f32, sum_axis_keepdims, Dtype};
    let dim = x.shape().last().copied().unwrap_or(1);
    let y = x.astype(Dtype::F32, device)?;
    let sq = multiply(&y, &y, device)?;
    let mean = divide(
        &sum_axis_keepdims(&sq, -1, device)?,
        &scalar_f32(dim as f32),
        device,
    )?;
    let inv = rsqrt(&add(&mean, &scalar_f32(eps), device)?, device)?;
    let y = multiply(&multiply(&y, &inv, device)?, gamma_f32, device)?;
    y.astype(x.dtype(), device)
}
