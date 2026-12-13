//! Qwen4 sparse-MoE assembly using the shared Qwen3.5 routing kernel.
//!
//! The checkpoint tensor namespace and outer hyper-connection path stay
//! Qwen4-specific. Only the mathematically compatible router, routed SwiGLU,
//! and sigmoid-gated shared expert are shared.

#![allow(
    dead_code,
    reason = "used when the native Qwen4 loader wires decoder layers"
)]

use rmlx_core::error::Result;

use crate::{layers::Linear, qwen3_5_moe::moe::SparseMoeBlock};

use super::config::Qwen4ExpConfig;

/// Build the Qwen4 MoE block from the checkpoint's per-layer tensor namespace.
pub(super) fn load_block(
    mlp_prefix: &str,
    cfg: &Qwen4ExpConfig,
    linear: &impl Fn(&str) -> Result<Linear>,
) -> Result<SparseMoeBlock> {
    crate::qwen3_5_moe::moe::qwen4_sparse_moe(
        linear(&format!("{mlp_prefix}.gate"))?,
        linear(&format!("{mlp_prefix}.switch_mlp.gate_proj"))?,
        linear(&format!("{mlp_prefix}.switch_mlp.up_proj"))?,
        linear(&format!("{mlp_prefix}.switch_mlp.down_proj"))?,
        linear(&format!("{mlp_prefix}.shared_expert.gate_proj"))?,
        linear(&format!("{mlp_prefix}.shared_expert.up_proj"))?,
        linear(&format!("{mlp_prefix}.shared_expert.down_proj"))?,
        linear(&format!("{mlp_prefix}.shared_expert_gate"))?,
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.norm_topk_prob,
    )
}
