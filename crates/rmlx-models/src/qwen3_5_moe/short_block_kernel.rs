//! Short-block (2..=8 token) affine-4bit expert gate/up kernel.
//!
//! Port of the reference `short_block_affine4_switch_gate_up` kernel (mlx_vlm
//! `fast_ops.py::exact_affine_switch_gate_up`). For 2..=8 token blocks the
//! reference projects the selected experts with this decode-exact kernel
//! (qmv-order reductions; adjacent tokens sharing an expert are paired)
//! instead of `gather_qmm`; the two differ by one bf16 ulp. The MSL is
//! generated verbatim from the reference for `group_size=64`, 4-bit packing,
//! 4 results per simdgroup and 2 simdgroups.

use std::sync::OnceLock;

use rmlx_core::error::{Error, Result};
use rmlx_mlx::metal_kernel::{MetalKernel, MetalKernelInvoke};
use rmlx_mlx::{Array, Device, Dtype};

/// Quantization group size baked into the kernel header.
const GROUP_SIZE: i32 = 64;
const NUM_SIMDGROUPS: i32 = 2;
/// Largest token block the reference routes through the short-block kernels.
pub(crate) const SHORT_BLOCK_MAX: i32 = 8;

const KERNEL_HEADER: &str = r#"
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int PACK_FACTOR = 8;
constant constexpr int BYTES_PER_PACK = 4;
constant constexpr int PACKS_PER_THREAD = 2;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD =
    64 / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int NUM_SIMDGROUPS = 2;
constant constexpr int ROWS_PER_TG =
    RESULTS_PER_SIMDGROUP * NUM_SIMDGROUPS;

template <typename T>
inline float load_affine4_vector_exact(
    const device T* x,
    thread float* x_thread) {
  float sum = 0.0f;
  // Match MLX's qmv: promote before adding, not after a low-precision sum.
  for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
    sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
    x_thread[i] = x[i];
    x_thread[i + 1] = x[i + 1] / 16.0f;
    x_thread[i + 2] = x[i + 2] / 256.0f;
    x_thread[i + 3] = x[i + 3] / 4096.0f;
  }
  return sum;
}

inline float affine4_qdot_exact(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
  float sum) {
  float accum = 0.0f;
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < VALUES_PER_THREAD / 4; ++i) {
    accum +=
        (x_thread[4 * i] * (ws[i] & 0x000f) +
         x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
         x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
         x_thread[4 * i + 3] * (ws[i] & 0xf000));
  }
  return scale * accum + sum * bias;
}
"#;

const KERNEL_SOURCE: &str = r#"
uint n_tile = threadgroup_position_in_grid.y;
uint route = threadgroup_position_in_grid.z;
uint simd_gid = simdgroup_index_in_threadgroup;
uint simd_lid = thread_index_in_simdgroup;

int out_row = int(n_tile) * ROWS_PER_TG +
    int(simd_gid) * RESULTS_PER_SIMDGROUP;
int token = int(route) / TOP_K;
int batch = token / VERIFY_T;
int time = token - batch * VERIFY_T;
int batch_route = batch * VERIFY_T * TOP_K;
int expert = int(indices[route]);
int paired_route = -1;
if ((time & 1) == 0 && time + 1 < VERIFY_T) {
  int next_route = batch_route + (time + 1) * TOP_K;
  for (int other = 0; other < TOP_K; ++other) {
    if (int(indices[next_route + other]) == expert) {
      paired_route = next_route + other;
      break;
    }
  }
} else if ((time & 1) != 0) {
  int previous_route = batch_route + (time - 1) * TOP_K;
  for (int other = 0; other < TOP_K; ++other) {
    if (int(indices[previous_route + other]) == expert) {
      return;
    }
  }
}
int pair_count = paired_route >= 0 ? 2 : 1;
constexpr int W_ROW_BYTES = K_SIZE * 4 / 8;
constexpr int W_EXPERT_BYTES = N_SIZE * W_ROW_BYTES;
constexpr int GROUPS = K_SIZE / GROUP_SIZE;
constexpr int S_EXPERT_SIZE = N_SIZE * GROUPS;

const device uint8_t* up_ws = (const device uint8_t*)up_w +
    expert * W_EXPERT_BYTES + out_row * W_ROW_BYTES +
    int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
const device T* up_sc = up_scales + expert * S_EXPERT_SIZE +
    out_row * GROUPS + int(simd_lid) / SCALE_STEP_PER_THREAD;
const device T* up_bs = up_biases + expert * S_EXPERT_SIZE +
    out_row * GROUPS + int(simd_lid) / SCALE_STEP_PER_THREAD;
const device uint8_t* gate_ws = (const device uint8_t*)gate_w +
    expert * W_EXPERT_BYTES + out_row * W_ROW_BYTES +
    int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
const device T* gate_sc = gate_scales + expert * S_EXPERT_SIZE +
    out_row * GROUPS + int(simd_lid) / SCALE_STEP_PER_THREAD;
const device T* gate_bs = gate_biases + expert * S_EXPERT_SIZE +
    out_row * GROUPS + int(simd_lid) / SCALE_STEP_PER_THREAD;
const device T* xk[2];
xk[0] = x + token * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;
int paired_token = paired_route >= 0 ? paired_route / TOP_K : token;
xk[1] = x + paired_token * K_SIZE +
    int(simd_lid) * VALUES_PER_THREAD;

float up_result[2][RESULTS_PER_SIMDGROUP] = {0.0f};
float gate_result[2][RESULTS_PER_SIMDGROUP] = {0.0f};
float x_thread[2][VALUES_PER_THREAD];

for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
  float sums[2];
  for (int pair = 0; pair < pair_count; ++pair) {
    sums[pair] = load_affine4_vector_exact<T>(xk[pair], x_thread[pair]);
  }
  for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
    const device uint8_t* uw = up_ws + row * W_ROW_BYTES;
    const device T* us = up_sc + row * GROUPS;
    const device T* ub = up_bs + row * GROUPS;
    const device uint8_t* gw = gate_ws + row * W_ROW_BYTES;
    const device T* gs = gate_sc + row * GROUPS;
    const device T* gb = gate_bs + row * GROUPS;
    for (int pair = 0; pair < pair_count; ++pair) {
      up_result[pair][row] += affine4_qdot_exact(
          uw, x_thread[pair], float(us[0]), float(ub[0]), sums[pair]);
      gate_result[pair][row] += affine4_qdot_exact(
          gw, x_thread[pair], float(gs[0]), float(gb[0]), sums[pair]);
    }
  }
  up_ws += BLOCK_SIZE * 4 / 8;
  up_sc += BLOCK_SIZE / GROUP_SIZE;
  up_bs += BLOCK_SIZE / GROUP_SIZE;
  gate_ws += BLOCK_SIZE * 4 / 8;
  gate_sc += BLOCK_SIZE / GROUP_SIZE;
  gate_bs += BLOCK_SIZE / GROUP_SIZE;
  xk[0] += BLOCK_SIZE;
  xk[1] += BLOCK_SIZE;
}

for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
  int n = out_row + row;
  for (int pair = 0; pair < pair_count; ++pair) {
    float up_value = simd_sum(up_result[pair][row]);
    float gate_value = simd_sum(gate_result[pair][row]);
    if (simd_lid == 0 && n < N_SIZE) {
      int output_route = pair == 0 ? int(route) : paired_route;
      up_y[output_route * N_SIZE + n] = T(up_value);
      gate_y[output_route * N_SIZE + n] = T(gate_value);
    }
  }
}
"#;

static KERNEL: OnceLock<Result<MetalKernel>> = OnceLock::new();

fn kernel_handle() -> Result<&'static MetalKernel> {
    KERNEL
        .get_or_init(|| {
            MetalKernel::new(
                "qwen4_short_block_affine4_switch_gate_up",
                KERNEL_HEADER,
                KERNEL_SOURCE,
                &[
                    "x",
                    "indices",
                    "up_w",
                    "up_scales",
                    "up_biases",
                    "gate_w",
                    "gate_scales",
                    "gate_biases",
                ],
                &["up_y", "gate_y"],
            )
        })
        .as_ref()
        .map_err(|e| Error::Mlx(format!("qwen4 short-block gate/up kernel init: {e}")))
}

/// One expert projection's quantized tensors.
pub(crate) struct AffineExpert<'a> {
    pub weight: &'a Array,
    pub scales: &'a Array,
    pub biases: &'a Array,
    pub group_size: i32,
    pub bits: i32,
}

/// Project `x` `[1, L, K]` (bf16/f16, `1 < L <= 8`) through the routed
/// experts' up and gate weights. Returns `None` when the configuration is
/// outside what the reference kernel supports, so the caller falls back to
/// `gather_qmm`. Outputs are `[1, L, top_k, N]`, `(up, gate)`.
pub(crate) fn short_block_gate_up(
    up: &AffineExpert<'_>,
    gate: &AffineExpert<'_>,
    x: &Array,
    indices: &Array,
    device: Device,
) -> Result<Option<(Array, Array)>> {
    let xs = x.shape();
    let is = indices.shape();
    if device != Device::Gpu
        || xs.len() != 3
        || is.len() != 3
        || xs[0] != 1
        || xs[1] <= 1
        || xs[1] > SHORT_BLOCK_MAX
        || is[0] != 1
        || is[1] != xs[1]
        || !matches!(x.dtype(), Dtype::Bf16 | Dtype::F16)
        || up.bits != 4
        || gate.bits != 4
        || up.group_size != GROUP_SIZE
        || gate.group_size != GROUP_SIZE
        || up.scales.dtype() != x.dtype()
        || up.biases.dtype() != x.dtype()
        || gate.scales.dtype() != x.dtype()
        || gate.biases.dtype() != x.dtype()
        || up.weight.shape() != gate.weight.shape()
    {
        return Ok(None);
    }
    let (length, k_size) = (xs[1], xs[2]);
    let top_k = is[2];
    let wshape = up.weight.shape();
    if wshape.len() != 3 {
        return Ok(None);
    }
    let n_size = wshape[1];
    if wshape[2] * 8 != k_size || k_size % 512 != 0 || n_size % 8 != 0 {
        return Ok(None);
    }

    let indices = indices.astype(Dtype::I32, device)?;
    let x = x.contiguous(device)?;
    let mut invoke = MetalKernelInvoke::new();
    invoke.add_input(&x)?;
    invoke.add_input(&indices)?;
    invoke.add_input(up.weight)?;
    invoke.add_input(up.scales)?;
    invoke.add_input(up.biases)?;
    invoke.add_input(gate.weight)?;
    invoke.add_input(gate.scales)?;
    invoke.add_input(gate.biases)?;
    let out_shape = [1, length, top_k, n_size];
    invoke.add_output_shape(&out_shape, x.dtype())?;
    invoke.add_output_shape(&out_shape, x.dtype())?;
    invoke.set_template_dtype("T", x.dtype())?;
    invoke.set_template_int("VERIFY_T", length)?;
    invoke.set_template_int("K_SIZE", k_size)?;
    invoke.set_template_int("N_SIZE", n_size)?;
    invoke.set_template_int("TOP_K", top_k)?;
    invoke.set_template_int("GROUP_SIZE", GROUP_SIZE)?;
    invoke.set_grid(32, 2 * (n_size / 8), length * top_k)?;
    invoke.set_thread_group(32, NUM_SIMDGROUPS, 1)?;

    let mut outputs = kernel_handle()?.apply(invoke, device)?;
    if outputs.len() != 2 {
        return Err(Error::Mlx(
            "qwen4 short-block gate/up kernel returned an unexpected output count".into(),
        ));
    }
    let gate_y = outputs.remove(1);
    let up_y = outputs.remove(0);
    Ok(Some((up_y, gate_y)))
}
