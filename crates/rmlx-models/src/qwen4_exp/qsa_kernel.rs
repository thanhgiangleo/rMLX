//! Indexed sparse QSA prefill attention kernel.
//!
//! Port of the reference `qwen4_exp_qsa_sparse_attention` Metal kernel. The
//! reference runs causal QSA prefill through this kernel rather than through
//! dense masked SDPA; the two reduce in different orders (interleaved
//! per-simdgroup online softmax vs. SDPA's tiling), so matching the reference
//! to bf16 tolerance requires the same kernel. The MSL body is kept verbatim.

use std::sync::OnceLock;

use rmlx_core::error::{Error, Result};
use rmlx_mlx::metal_kernel::{MetalKernel, MetalKernelInvoke};
use rmlx_mlx::{sort, Array, Device, Dtype};

const KERNEL_HEADER: &str = "#include <metal_simdgroup>\nusing namespace metal;\n";

const KERNEL_SOURCE: &str = r#"
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_head_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_head_idx / NUM_Q_HEADS;
    int q_head_idx = batch_head_idx - batch_idx * NUM_Q_HEADS;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
        o[i] = 0;
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    // The selected blocks are sorted by token position before launch. Each
    // SIMD group owns an interleaved subset and the final reduction combines
    // their independent online-softmax states.
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U score = -3.4028234663852886e38f;
        if (valid) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    // QSA also attends the incomplete block immediately after the selected
    // complete blocks. It contains at most BLOCK_SIZE - 1 tokens.
    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_pos = tail_start + int(simd_gid);
    bool valid_tail = tail_pos < query_end && tail_pos < key_length;
    if (valid_tail) {
        const device T* kptr =
            keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                     tail_pos) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        U score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * static_cast<U>(kptr[j]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const device T* vptr =
            values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                       tail_pos) * D_SIZE) +
            int(simd_lid) * v_per_thread;
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"#;

static QSA_SPARSE_KERNEL: OnceLock<Result<MetalKernel>> = OnceLock::new();

fn kernel_handle() -> Result<&'static MetalKernel> {
    QSA_SPARSE_KERNEL
        .get_or_init(|| {
            MetalKernel::new(
                "qwen4_exp_qsa_sparse_attention",
                KERNEL_HEADER,
                KERNEL_SOURCE,
                &[
                    "queries",
                    "keys",
                    "values",
                    "block_indices",
                    "query_ends",
                    "scale",
                    "k_size",
                ],
                &["out"],
            )
        })
        .as_ref()
        .map_err(|e| Error::Mlx(format!("qsa sparse kernel init: {e}")))
}

/// Whether the indexed sparse kernel supports this call (reference plan
/// `INDEXED_SPARSE_PREFILL`): GPU, bf16/f16 Q/K/V, `q_len > 1`, GQA-divisible
/// heads, and a head width that is a multiple of 32.
pub(crate) fn qsa_sparse_supported(queries: &Array, keys: &Array, device: Device) -> bool {
    let q = queries.shape();
    let k = keys.shape();
    device == Device::Gpu
        && q.len() == 4
        && k.len() == 4
        && q[2] > 1
        && matches!(queries.dtype(), Dtype::Bf16 | Dtype::F16)
        && keys.dtype() == queries.dtype()
        && k[1] > 0
        && q[1] % k[1] == 0
        && q[3] == k[3]
        && q[3] % 32 == 0
}

/// Attend directly to QSA-selected blocks plus the incomplete tail.
///
/// `queries` `[B,H,Q,D]`, `keys`/`values` `[B,Hkv,K,D]`, `block_indices`
/// `[B,Q,topk]` (negative = unused slot), `query_ends` `[B,Q]`. Returns
/// `[B,H,Q,D]` in the query dtype.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the reference kernel contract"
)]
#[allow(
    clippy::indexing_slicing,
    reason = "ranks are validated by qsa_sparse_supported and the shape checks below"
)]
pub(crate) fn qsa_sparse_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    block_indices: &Array,
    query_ends: &Array,
    scale: f32,
    block_size: usize,
    device: Device,
) -> Result<Array> {
    if !qsa_sparse_supported(queries, keys, device) || values.shape() != keys.shape() {
        return Err(Error::Model(
            "Qwen4 QSA sparse kernel called with an unsupported configuration".into(),
        ));
    }
    let q = queries.shape();
    let k = keys.shape();
    let b = block_indices.shape();
    if b.len() != 3 || b[0] != q[0] || b[1] != q[2] || query_ends.shape() != [q[0], q[2]] {
        return Err(Error::Model(format!(
            "Qwen4 QSA sparse kernel shape mismatch: queries {q:?}, blocks {b:?}, ends {:?}",
            query_ends.shape()
        )));
    }
    let (batch, q_heads, q_len, d_size) = (q[0], q[1], q[2], q[3]);
    let kv_heads = k[1];
    let key_len = k[2];
    let topk = b[2];
    let block_size_i =
        i32::try_from(block_size).map_err(|_| Error::Model("QSA block size exceeds i32".into()))?;
    let selected_length = topk
        .checked_mul(block_size_i)
        .ok_or_else(|| Error::Model("QSA selected length overflow".into()))?;

    // Sorted block ids make each simdgroup's interleaved subset deterministic.
    let sorted = sort(&block_indices.astype(Dtype::I32, device)?, device)?;
    let ends = query_ends.astype(Dtype::I32, device)?;
    let scale_arr = Array::from_f32_slice(&[scale], &[1])?;
    let key_len_arr = Array::from_i32_slice(&[key_len], &[1])?;

    let kernel = kernel_handle()?;
    let mut invoke = MetalKernelInvoke::new();
    invoke.add_input(queries)?;
    invoke.add_input(keys)?;
    invoke.add_input(values)?;
    invoke.add_input(&sorted)?;
    invoke.add_input(&ends)?;
    invoke.add_input(&scale_arr)?;
    invoke.add_input(&key_len_arr)?;
    invoke.add_output_shape(&q, queries.dtype())?;
    invoke.set_template_dtype("T", queries.dtype())?;
    invoke.set_template_int("D_SIZE", d_size)?;
    invoke.set_template_int("Q_LEN", q_len)?;
    invoke.set_template_int("NUM_Q_HEADS", q_heads)?;
    invoke.set_template_int("NUM_KV_HEADS", kv_heads)?;
    invoke.set_template_int("GQA_FACTOR", q_heads / kv_heads)?;
    invoke.set_template_int("BLOCK_SIZE", block_size_i)?;
    invoke.set_template_int("TOPK_BLOCKS", topk)?;
    invoke.set_template_int("SELECTED_LENGTH", selected_length)?;
    invoke.set_grid(1024, batch * q_heads * q_len, 1)?;
    invoke.set_thread_group(1024, 1, 1)?;

    let mut outputs = kernel.apply(invoke, device)?;
    if outputs.is_empty() {
        return Err(Error::Mlx("qsa sparse kernel returned no output".into()));
    }
    Ok(outputs.remove(0))
}
