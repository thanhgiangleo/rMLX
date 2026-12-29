//! Text-only MRoPE apply kernel (half-split pairing).
//!
//! Port of the reference `_mrope_apply_kernel` (mlx_vlm `rope_utils.py`). The
//! reference rotates Q/K in a custom Metal kernel that computes
//! `angle = pos * inv_freq[i]` in F32 and rounds the rotated pair once to the
//! activation dtype. `mlx_fast_rope` evaluates the angle differently and lands
//! one bf16 ulp away on some elements, which compounds across layers. For
//! text-only inputs the three MRoPE position axes are identical, so the
//! position selector reduces to the identity.

use std::sync::OnceLock;

use rmlx_core::error::{Error, Result};
use rmlx_mlx::metal_kernel::{MetalKernel, MetalKernelInvoke};
use rmlx_mlx::{arange, divide, power, scalar_f32, Array, Device, Dtype};

const KERNEL_HEADER: &str = "";

// `inv_freq` is derived exactly like `compute_inv_freq`:
// `1 / (base ** (arange(0, dim, 2) / dim))`, all in F32.
const KERNEL_SOURCE: &str = r#"
    uint elem = thread_position_in_grid.x;
    const int half_dim = ROT_DIM / 2;
    const int q_heads = x_shape[1];
    const int q_len = x_shape[2];
    const int q_dim = x_shape[3];
    const int slots = half_dim + q_dim - ROT_DIM;
    const int work_size = x_shape[0] * q_heads * q_len * slots;
    if (elem >= uint(work_size)) {
        return;
    }
    int local = int(elem);
    int slot = local % slots;
    int tmp = local / slots;
    int t = tmp % q_len;
    int base_idx = tmp * q_dim;

    if (slot >= half_dim) {
        int pass_idx = base_idx + ROT_DIM + slot - half_dim;
        x_out[pass_idx] = x[pass_idx];
        return;
    }

    float inv_freq = static_cast<float>(inv_freq_arr[slot]);
    float pos = static_cast<float>(int(offset[0]) + t * int(offset[1]));
    float angle = pos * inv_freq;
    float c = metal::cos(angle);
    float s = metal::sin(angle);

    int pair_d = slot + half_dim;
    float xv = static_cast<float>(x[base_idx + slot]);
    float xp = static_cast<float>(x[base_idx + pair_d]);
    x_out[base_idx + slot] = static_cast<T>(xv * c - xp * s);
    x_out[base_idx + pair_d] = static_cast<T>(xp * c + xv * s);
"#;

static ROPE_KERNEL: OnceLock<Result<MetalKernel>> = OnceLock::new();

fn kernel_handle() -> Result<&'static MetalKernel> {
    ROPE_KERNEL
        .get_or_init(|| {
            MetalKernel::new(
                "qwen4_exp_mrope_text_apply",
                KERNEL_HEADER,
                KERNEL_SOURCE,
                &["x", "offset", "inv_freq_arr"],
                &["x_out"],
            )
        })
        .as_ref()
        .map_err(|e| Error::Mlx(format!("qwen4 rope kernel init: {e}")))
}

/// Rotate the first `rot_dim` channels of `x` `[B,H,S,D]` for text positions
/// `offset + t*stride` (stride 1 for tokens, the compression ratio for pooled
/// block keys), passing the remaining channels through unchanged.
pub(crate) fn qwen4_text_rope(
    x: &Array,
    rot_dim: i32,
    base: f32,
    offset: i32,
    stride: i32,
    device: Device,
) -> Result<Array> {
    let shape = x.shape();
    if device != Device::Gpu
        || shape.len() != 4
        || rot_dim <= 0
        || rot_dim % 2 != 0
        || rot_dim > shape[3]
        || !matches!(x.dtype(), Dtype::Bf16 | Dtype::F16)
    {
        return Err(Error::Model(
            "Qwen4 text rope kernel called with an unsupported configuration".into(),
        ));
    }
    let slots = rot_dim / 2 + shape[3] - rot_dim;
    let work = shape[0] * shape[1] * shape[2] * slots;
    let offset_arr = Array::from_i32_slice(&[offset, stride], &[2])?;
    // Same expression as mlx_vlm `compute_inv_freq`: 1 / (base ** (arange(0, dim, 2) / dim)).
    let exponents = divide(
        &arange(0.0, f64::from(rot_dim), 2.0, device)?,
        &scalar_f32(rot_dim as f32),
        device,
    )?;
    let inv_freq = divide(
        &scalar_f32(1.0),
        &power(&scalar_f32(base), &exponents, device)?,
        device,
    )?;

    let mut invoke = MetalKernelInvoke::new();
    invoke.add_input(x)?;
    invoke.add_input(&offset_arr)?;
    invoke.add_input(&inv_freq)?;
    invoke.add_output_shape(&shape, x.dtype())?;
    invoke.set_template_dtype("T", x.dtype())?;
    invoke.set_template_int("ROT_DIM", rot_dim)?;
    invoke.set_grid(work, 1, 1)?;
    invoke.set_thread_group(256, 1, 1)?;
    let mut outputs = kernel_handle()?.apply(invoke, device)?;
    if outputs.is_empty() {
        return Err(Error::Mlx("qwen4 rope kernel returned no output".into()));
    }
    Ok(outputs.remove(0))
}
