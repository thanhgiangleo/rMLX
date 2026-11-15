//! Single-image NaViT vision encoder and spatial projector.
use super::{checked, rotary, Linear, VisionConfig};
use crate::load_util::Weights;
use rmlx_core::error::{Error, Result};
use rmlx_mlx::{add, multiply, Array, Device, Dtype};

struct Norm {
    weight: Array,
    bias: Array,
    eps: f32,
}
impl Norm {
    fn load(w: &Weights<'_>, base: &str, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: checked(w, &format!("{base}.weight"), &[dim as i32])?,
            bias: checked(w, &format!("{base}.bias"), &[dim as i32])?,
            eps,
        })
    }
    fn forward(&self, x: &Array, d: Device) -> Result<Array> {
        let mut shape = x.shape();
        let dim = shape
            .last()
            .copied()
            .ok_or_else(|| Error::Model("LayerNorm empty shape".into()))?;
        let last = shape
            .last_mut()
            .ok_or_else(|| Error::Model("LayerNorm empty shape".into()))?;
        *last = 1;
        let f = x.astype(Dtype::F32, d)?;
        let inv = rmlx_mlx::scalar_f32(1.0 / dim as f32); // f32-ok: LayerNorm statistics accumulate in f32, cast before returning.
        let mean = multiply(&rmlx_mlx::sum_axis(&f, -1, d)?.reshape(&shape, d)?, &inv, d)?;
        let xc = rmlx_mlx::subtract(&f, &mean, d)?;
        let var = multiply(
            &rmlx_mlx::sum_axis(&multiply(&xc, &xc, d)?, -1, d)?.reshape(&shape, d)?,
            &inv,
            d,
        )?;
        let denom = rmlx_mlx::sqrt(&add(&var, &rmlx_mlx::scalar_f32(self.eps), d)?, d)?; // f32-ok: norm stats only.
                                                                                         // fast.layer_norm applies affine in f32 then casts to the input dtype.
        let norm = rmlx_mlx::divide(&xc, &denom, d)?;
        add(
            &multiply(&norm, &self.weight.astype(Dtype::F32, d)?, d)?,
            &self.bias.astype(Dtype::F32, d)?,
            d,
        )?
        .astype(x.dtype(), d)
    }
}
struct Block {
    n1: Norm,
    n2: Norm,
    qkv: Linear,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
}
pub(super) struct Vision {
    patch: Linear,
    pos: Vec<f32>,
    side: usize,
    blocks: Vec<Block>,
    post: Norm,
    pre: Norm,
    fc1: Linear,
    fc2: Linear,
    dim: usize,
    heads: usize,
    patch_size: usize,
    eps: f32,
}
impl Vision {
    pub(super) fn load(w: &Weights<'_>, cfg: &VisionConfig, text_dim: usize) -> Result<Self> {
        let dim = cfg.hidden_size;
        let ps = cfg.patch_size;
        let f = cfg.intermediate_size;
        let patch = checked(
            w,
            "visual.embeddings.patch_embedding.weight",
            &[dim as i32, ps as i32, ps as i32, 3],
        )?
        .transpose(&[0, 3, 1, 2], Device::Cpu)?
        .reshape(&[dim as i32, (3 * ps * ps) as i32], Device::Cpu)?;
        let patch = Linear {
            weight: patch,
            bias: Some(checked(
                w,
                "visual.embeddings.patch_embedding.bias",
                &[dim as i32],
            )?),
        };
        let p = w.array("visual.embeddings.position_embedding.weight")?;
        let pshape = p.shape();
        let rows = pshape.first().copied().unwrap_or(0) as usize;
        let side = (rows as f64).sqrt() as usize;
        if side * side != rows || pshape != [rows as i32, dim as i32] || p.dtype() != Dtype::Bf16 {
            return Err(Error::Loader("invalid learned vision positions".into()));
        }
        let p = p.astype(Dtype::F32, Device::Cpu)?;
        p.eval()?;
        let pos = p
            .to_bytes()?
            .chunks_exact(4)
            .map(|c| {
                c.try_into()
                    .map(f32::from_le_bytes)
                    .map_err(|_| Error::Loader("invalid position bytes".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut blocks = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let b = format!("visual.layers.{i}");
            blocks.push(Block {
                n1: Norm::load(w, &format!("{b}.layer_norm1"), dim, 1e-6)?,
                n2: Norm::load(w, &format!("{b}.layer_norm2"), dim, 1e-6)?,
                qkv: Linear::load(w, &format!("{b}.self_attn.qkv"), dim, 3 * dim, true)?,
                out: Linear::load(w, &format!("{b}.self_attn.out_proj"), dim, dim, true)?,
                fc1: Linear::load(w, &format!("{b}.mlp.fc1"), dim, f, true)?,
                fc2: Linear::load(w, &format!("{b}.mlp.fc2"), f, dim, true)?,
            });
        }
        Ok(Self {
            patch,
            pos,
            side,
            blocks,
            post: Norm::load(w, "visual.post_layernorm", dim, cfg.layer_norm_eps)?,
            pre: Norm::load(w, "visual.projector.pre_norm", dim, 1e-6)?,
            fc1: Linear::load(w, "visual.projector.linear_1", dim * 4, dim * 4, true)?,
            fc2: Linear::load(w, "visual.projector.linear_2", dim * 4, text_dim, true)?,
            dim,
            heads: cfg.num_attention_heads,
            patch_size: ps,
            eps: cfg.layer_norm_eps,
        })
    }
    fn interpolate(&self, gh: usize, gw: usize, d: Device) -> Result<Array> {
        let mut out = vec![0f32; gh * gw * self.dim];
        for h in 0..gh {
            for w in 0..gw {
                // Match mlx-vlm bilinear_interpolate (half-pixel coordinates).
                let y = if gh == 1 {
                    0.0
                } else {
                    (h as f32 + 0.5) * self.side as f32 / gh as f32 - 0.5
                };
                let x = if gw == 1 {
                    0.0
                } else {
                    (w as f32 + 0.5) * self.side as f32 / gw as f32 - 0.5
                };
                let yf = (y.floor() as i32).clamp(0, self.side as i32 - 1) as usize;
                let xf = (x.floor() as i32).clamp(0, self.side as i32 - 1) as usize;
                let yc = (y.floor() as i32 + 1).clamp(0, self.side as i32 - 1) as usize;
                let xc = (x.floor() as i32 + 1).clamp(0, self.side as i32 - 1) as usize;
                let ry = y - yf as f32;
                let rx = x - xf as f32;
                for k in 0..self.dim {
                    let get = |r, c| {
                        self.pos
                            .get((r * self.side + c) * self.dim + k)
                            .copied()
                            .ok_or_else(|| Error::Model("vision position index".into()))
                    };
                    let v = (1.0 - ry) * (1.0 - rx) * get(yf, xf)?
                        + (1.0 - ry) * rx * get(yf, xc)?
                        + ry * (1.0 - rx) * get(yc, xf)?
                        + ry * rx * get(yc, xc)?;
                    *out.get_mut((h * gw + w) * self.dim + k)
                        .ok_or_else(|| Error::Model("vision interpolation output".into()))? = v;
                }
            }
        }
        Array::from_f32_slice(&out, &[(gh * gw) as i32, self.dim as i32])?.astype(Dtype::Bf16, d)
    }
    pub(super) fn forward(&self, pixels: &[f32], gh: usize, gw: usize, d: Device) -> Result<Array> {
        let n = (gh * gw) as i32;
        let dim = self.dim as i32;
        let heads = self.heads as i32;
        let hd = dim / heads;
        if hd % 4 != 0 {
            return Err(Error::Model(
                "vision RoPE head dimension must be divisible by four".into(),
            ));
        }
        let x =
            Array::from_f32_slice(pixels, &[n, (3 * self.patch_size * self.patch_size) as i32])?
                .astype(Dtype::Bf16, d)?;
        let mut h = add(
            &self.patch.forward(&x, d)?,
            &self.interpolate(gh, gw, d)?,
            d,
        )?;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for y in 0..gh {
            for x in 0..gw {
                for j in 0..hd {
                    let half = j % (hd / 2);
                    let axis = if half < hd / 4 { y } else { x };
                    let freq = half % (hd / 4);
                    let angle = axis as f32 * 10000f32.powf(-(2 * freq) as f32 / (hd / 2) as f32);
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
        // Reference vision rotation promotes Q/K to f32, then casts back.
        let cos = Array::from_f32_slice(&cos, &[1, 1, n, hd])?;
        let sin = Array::from_f32_slice(&sin, &[1, 1, n, hd])?;
        for (i, b) in self.blocks.iter().enumerate() {
            let x = b.n1.forward(&h, d)?;
            let qkv = b
                .qkv
                .forward(&x, d)?
                .reshape(&[n, 3, heads, hd], d)?
                .transpose(&[1, 2, 0, 3], d)?;
            let part = |idx| qkv.slice(&[idx, 0, 0, 0], &[idx + 1, heads, n, hd], &[1, 1, 1, 1], d);
            let q =
                rotary(&part(0)?.astype(Dtype::F32, d)?, &cos, &sin, d)?.astype(Dtype::Bf16, d)?;
            let k =
                rotary(&part(1)?.astype(Dtype::F32, d)?, &cos, &sin, d)?.astype(Dtype::Bf16, d)?;
            let v = part(2)?;
            let att = rmlx_mlx::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                (hd as f32).powf(-0.5),
                "",
                None,
                d,
            )?;
            let att = att.transpose(&[0, 2, 1, 3], d)?.reshape(&[n, dim], d)?;
            h = add(&h, &b.out.forward(&att, d)?, d)?;
            h = add(
                &h,
                &b.fc2.forward(
                    &rmlx_mlx::gelu(&b.fc1.forward(&b.n2.forward(&h, d)?, d)?, d)?,
                    d,
                )?,
                d,
            )?;
            h.eval()?;
            tracing::debug!(
                layer = i,
                patches = n,
                eps = self.eps,
                "PaddleOCR vision layer"
            );
        }
        let h = self.pre.forward(&self.post.forward(&h, d)?, d)?;
        let h = h
            .reshape(&[(gh / 2) as i32, 2, (gw / 2) as i32, 2, dim], d)?
            .transpose(&[0, 2, 1, 3, 4], d)?
            .reshape(&[n / 4, dim * 4], d)?;
        self.fc2
            .forward(&rmlx_mlx::gelu(&self.fc1.forward(&h, d)?, d)?, d)
    }
}
