//! Experimental native BF16 PaddleOCR-VL inference.
//!
//! Isolated from the production architecture registry until real-checkpoint
//! parity and the standard multi-architecture regression gates pass. Reference:
//! ml-explore/mlx-vlm (MIT), models/paddleocr_vl/{language,vision}.py.
//! Only single-image, single-sequence OCR is implemented; no prefix/vision cache.

mod processor;
#[cfg(test)]
#[path = "tests.rs"]
mod tests;
mod vision;

use crate::layers::RmsNorm;
use crate::load_util::Weights;
use rmlx_core::error::{Error, Result};
use rmlx_kv_quant::{KvCache, KvQuant};
use rmlx_loader::ShardSet;
use rmlx_mlx::{Array, Device, Dtype};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub(super) struct VisionConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    layer_norm_eps: f32,
}
#[derive(Debug, Deserialize)]
struct RopeConfig {
    mrope_section: Vec<usize>,
}
#[derive(Debug, Deserialize)]
#[allow(
    clippy::struct_excessive_bools,
    clippy::struct_field_names,
    reason = "deserialize model-side config fields verbatim"
)]
pub(super) struct Config {
    model_type: String,
    hidden_size: usize,
    head_dim: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    vocab_size: usize,
    image_token_id: u32,
    eos_token_id: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    rope_scaling: RopeConfig,
    use_bias: bool,
    use_3d_rope: bool,
    rope_is_neox_style: bool,
    tie_word_embeddings: bool,
    vision_config: VisionConfig,
}
impl Config {
    fn validate(&self) -> Result<()> {
        if self.model_type != "paddleocr_vl"
            || self.use_bias
            || !self.use_3d_rope
            || !self.rope_is_neox_style
            || self.tie_word_embeddings
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || self.rope_scaling.mrope_section.len() != 3
            || self.rope_scaling.mrope_section.iter().sum::<usize>() * 2 != self.head_dim
            || !self
                .vision_config
                .hidden_size
                .is_multiple_of(self.vision_config.num_attention_heads.max(1))
            || self.vision_config.num_attention_heads == 0
            || self.vision_config.spatial_merge_size != 2
            || self.vision_config.patch_size != 14
        {
            return Err(Error::Model("unsupported PaddleOCR-VL configuration (BF16, half-split 3D RoPE, merge=2 required)".into()));
        }
        Ok(())
    }
}

// The checkpoint is BF16 only. Quantized tensors are explicitly rejected by
// expected-shape/dtype checks rather than silently interpreted as plain weights.
struct Linear {
    weight: Array,
    bias: Option<Array>,
}
impl Linear {
    fn load(w: &Weights<'_>, base: &str, input: usize, output: usize, bias: bool) -> Result<Self> {
        let weight = checked(w, &format!("{base}.weight"), &[output as i32, input as i32])?;
        let bias = if bias {
            Some(checked(w, &format!("{base}.bias"), &[output as i32])?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }
    fn forward(&self, x: &Array, d: Device) -> Result<Array> {
        let y = rmlx_mlx::matmul(x, &self.weight.transpose(&[1, 0], d)?, d)?;
        match &self.bias {
            Some(b) => rmlx_mlx::add(&y, b, d),
            None => Ok(y),
        }
    }
}
fn checked(w: &Weights<'_>, name: &str, shape: &[i32]) -> Result<Array> {
    let a = w.array(name)?;
    if a.shape() != shape || a.dtype() != Dtype::Bf16 {
        return Err(Error::Loader(format!(
            "{name}: expected BF16 {shape:?}, found {:?} {:?}",
            a.dtype(),
            a.shape()
        )));
    }
    a.eval()?;
    Ok(a)
}
fn rms(w: &Weights<'_>, name: &str, dim: usize, eps: f32) -> Result<RmsNorm> {
    Ok(RmsNorm {
        weight: Some(checked(w, &format!("{name}.weight"), &[dim as i32])?),
        eps,
    })
}
struct Layer {
    norm1: RmsNorm,
    norm2: RmsNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// Native OCR experimental model. Not yet registered for production serving.
#[allow(missing_debug_implementations)]
pub struct PaddleOcr {
    cfg: Config,
    embed: Array,
    layers: Vec<Layer>,
    norm: RmsNorm,
    head: Linear,
    vision: vision::Vision,
    processor: processor::Processor,
    tokenizer: tokenizers::Tokenizer,
}
/// One completed greedy OCR request, without HTTP overhead.
#[derive(Debug, serde::Serialize)]
#[non_exhaustive]
pub struct OcrOutput {
    /// Decoded text (special tokens removed).
    pub text: String,
    /// Generated ids, including EOS if produced.
    pub tokens: Vec<u32>,
    /// Input prompt token count after image expansion.
    pub prompt_tokens: usize,
    /// Whether EOS was reached before the token limit.
    pub stopped: bool,
    /// Preprocess, vision, prefill, decode and total seconds.
    pub timings: [f64; 5],
}
impl PaddleOcr {
    /// Load a converted MLX BF16 snapshot. Never executes remote Python code.
    #[tracing::instrument(skip_all)]
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg: Config = serde_json::from_slice(
            &std::fs::read(dir.join("config.json")).map_err(|e| Error::Loader(e.to_string()))?,
        )
        .map_err(|e| Error::Loader(e.to_string()))?;
        cfg.validate()?;
        let shards = ShardSet::open_dir(dir)?;
        let w = Weights::scan_only(&shards);
        let embed = checked(
            &w,
            "language_model.model.embed_tokens.weight",
            &[cfg.vocab_size as i32, cfg.hidden_size as i32],
        )?;
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let b = format!("language_model.model.layers.{i}");
            let h = cfg.hidden_size;
            let f = cfg.intermediate_size;
            layers.push(Layer {
                norm1: rms(&w, &format!("{b}.input_layernorm"), h, cfg.rms_norm_eps)?,
                norm2: rms(
                    &w,
                    &format!("{b}.post_attention_layernorm"),
                    h,
                    cfg.rms_norm_eps,
                )?,
                q: Linear::load(
                    &w,
                    &format!("{b}.self_attn.q_proj"),
                    h,
                    cfg.num_attention_heads * cfg.head_dim,
                    false,
                )?,
                k: Linear::load(
                    &w,
                    &format!("{b}.self_attn.k_proj"),
                    h,
                    cfg.num_key_value_heads * cfg.head_dim,
                    false,
                )?,
                v: Linear::load(
                    &w,
                    &format!("{b}.self_attn.v_proj"),
                    h,
                    cfg.num_key_value_heads * cfg.head_dim,
                    false,
                )?,
                o: Linear::load(
                    &w,
                    &format!("{b}.self_attn.o_proj"),
                    cfg.num_attention_heads * cfg.head_dim,
                    h,
                    false,
                )?,
                gate: Linear::load(&w, &format!("{b}.mlp.gate_proj"), h, f, false)?,
                up: Linear::load(&w, &format!("{b}.mlp.up_proj"), h, f, false)?,
                down: Linear::load(&w, &format!("{b}.mlp.down_proj"), f, h, false)?,
            });
        }
        let norm = rms(
            &w,
            "language_model.model.norm",
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        let head = Linear::load(
            &w,
            "language_model.lm_head",
            cfg.hidden_size,
            cfg.vocab_size,
            false,
        )?;
        let vision = vision::Vision::load(&w, &cfg.vision_config, cfg.hidden_size)?;
        let processor = processor::Processor::load(dir)?;
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| Error::Loader(e.to_string()))?;
        tracing::info!(
            layers = cfg.num_hidden_layers,
            head_dim = cfg.head_dim,
            "PaddleOCR-VL BF16 loaded"
        );
        Ok(Self {
            cfg,
            embed,
            layers,
            norm,
            head,
            vision,
            processor,
            tokenizer,
        })
    }
    fn embed(&self, ids: &[u32], d: Device) -> Result<Array> {
        let ids = Array::from_i32_slice(
            &ids.iter().map(|&i| i as i32).collect::<Vec<_>>(),
            &[ids.len() as i32],
        )?;
        self.embed.take(&ids, 0, d)?.reshape(
            &[
                1,
                ids.shape().first().copied().unwrap_or(0),
                self.cfg.hidden_size as i32,
            ],
            d,
        )
    }
    fn forward(
        &self,
        mut h: Array,
        pos: &[[i64; 3]],
        caches: &mut [KvCache],
        d: Device,
    ) -> Result<Array> {
        use rmlx_mlx::{add, multiply, silu};
        let n = pos.len() as i32;
        let hd = self.cfg.head_dim as i32;
        let nh = self.cfg.num_attention_heads as i32;
        let nk = self.cfg.num_key_value_heads as i32;
        let (c, s) = mrope(
            pos,
            self.cfg.head_dim,
            self.cfg.rope_theta,
            &self.cfg.rope_scaling.mrope_section,
        )?;
        let c = Array::from_f32_slice(&c, &[1, 1, n, hd])?;
        let s = Array::from_f32_slice(&s, &[1, 1, n, hd])?;
        let offset = caches.first().map_or(0, KvCache::offset);
        let mode = crate::layers::pick_attn_mask_mode(offset, n);
        let mask = if mode == "array" {
            Some(crate::layers::build_chunked_prefill_mask(offset, n, d)?)
        } else {
            None
        };
        for (idx, (l, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            let x = l.norm1.forward(&h, d)?;
            let q = rotary(
                &l.q.forward(&x, d)?
                    .reshape(&[1, n, nh, hd], d)?
                    .transpose(&[0, 2, 1, 3], d)?
                    .astype(Dtype::F32, d)?,
                &c,
                &s,
                d,
            )?
            .astype(Dtype::Bf16, d)?;
            let k = rotary(
                &l.k.forward(&x, d)?
                    .reshape(&[1, n, nk, hd], d)?
                    .transpose(&[0, 2, 1, 3], d)?
                    .astype(Dtype::F32, d)?,
                &c,
                &s,
                d,
            )?
            .astype(Dtype::Bf16, d)?;
            let v =
                l.v.forward(&x, d)?
                    .reshape(&[1, n, nk, hd], d)?
                    .transpose(&[0, 2, 1, 3], d)?;
            let att = cache.update_and_sdpa(
                &q,
                &k,
                &v,
                (hd as f32).powf(-0.5),
                mode,
                mask.as_ref(),
                d,
            )?;
            h = add(
                &h,
                &l.o.forward(
                    &att.transpose(&[0, 2, 1, 3], d)?
                        .reshape(&[1, n, nh * hd], d)?,
                    d,
                )?,
                d,
            )?;
            let x = l.norm2.forward(&h, d)?;
            h = add(
                &h,
                &l.down.forward(
                    &multiply(&silu(&l.gate.forward(&x, d)?, d)?, &l.up.forward(&x, d)?, d)?,
                    d,
                )?,
                d,
            )?;
            tracing::trace!(layer = idx, offset, n, "PaddleOCR decoder layer");
        }
        let h = self.norm.forward(&h, d)?;
        self.head.forward(
            &h.slice(
                &[0, n - 1, 0],
                &[1, n, self.cfg.hidden_size as i32],
                &[1, 1, 1],
                d,
            )?,
            d,
        )
    }
    /// OCR one encoded PNG/JPEG. Fresh request-local KV and MRoPE state.
    #[tracing::instrument(skip_all, fields(max_tokens))]
    pub fn ocr(&self, bytes: &[u8], max_tokens: usize, d: Device) -> Result<OcrOutput> {
        let start = std::time::Instant::now();
        if max_tokens == 0 || max_tokens > 1024 {
            return Err(Error::Model(
                "experimental OCR max_tokens must be 1..=1024".into(),
            ));
        }
        let (pixels, gh, gw) = self.processor.prepare(bytes)?;
        let pre = start.elapsed().as_secs_f64();
        let vision_start = std::time::Instant::now();
        let image = self.vision.forward(&pixels, gh, gw, d)?;
        image.eval()?;
        let vision_time = vision_start.elapsed().as_secs_f64();
        let count = gh * gw / 4;
        let prompt = format!(
            "<|begin_of_sentence|>User: <|IMAGE_START|>{}<|IMAGE_END|>OCR:\nAssistant:\n",
            "<|IMAGE_PLACEHOLDER|>".repeat(count)
        );
        let ids = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Error::Model(e.to_string()))?
            .get_ids()
            .to_vec();
        let first = ids
            .iter()
            .position(|&id| id == self.cfg.image_token_id)
            .ok_or_else(|| Error::Model("image placeholder missing from tokenizer".into()))?;
        if ids
            .iter()
            .filter(|&&id| id == self.cfg.image_token_id)
            .count()
            != count
            || ids.len() + max_tokens > 8192
        {
            return Err(Error::Model(
                "invalid image expansion or context exceeds 8192".into(),
            ));
        }
        let (pos, next) = positions(ids.len(), first, gh / 2, gw / 2)?;
        let embeds = self.embed(&ids, d)?;
        let h = self.cfg.hidden_size as i32;
        let a = embeds.slice(&[0, 0, 0], &[1, first as i32, h], &[1, 1, 1], d)?;
        let b = embeds.slice(
            &[0, (first + count) as i32, 0],
            &[1, ids.len() as i32, h],
            &[1, 1, 1],
            d,
        )?;
        let image = image.reshape(&[1, count as i32, h], d)?;
        let input = rmlx_mlx::concatenate(&[&a, &image, &b], 1, d)?;
        // kv-layer-quants: uniform — experimental oracle uses unquantized BF16 KV only.
        let mut caches: Vec<_> = (0..self.cfg.num_hidden_layers)
            .map(|_| KvCache::with_quant_max_seq(KvQuant::None, 8192))
            .collect();
        let prefill_start = std::time::Instant::now();
        let mut logits = None;
        for lo in (0..ids.len()).step_by(256) {
            let hi = (lo + 256).min(ids.len());
            let chunk = input.slice(&[0, lo as i32, 0], &[1, hi as i32, h], &[1, 1, 1], d)?;
            let out = self.forward(
                chunk,
                pos.get(lo..hi)
                    .ok_or_else(|| Error::Model("position slice out of bounds".into()))?,
                &mut caches,
                d,
            )?;
            out.eval()?;
            logits = Some(out);
        }
        let logits = logits.ok_or_else(|| Error::Model("empty OCR prompt".into()))?;
        let mut token = argmax(&logits, d)?;
        let prefill = prefill_start.elapsed().as_secs_f64();
        let decode_start = std::time::Instant::now();
        let mut tokens = Vec::new();
        let mut stopped = false;
        for step in 0..max_tokens {
            tokens.push(token);
            tracing::trace!(token, step, "PaddleOCR greedy token");
            if token == self.cfg.eos_token_id {
                stopped = true;
                break;
            }
            if step + 1 < max_tokens {
                let p = next + step as i64;
                let out = self.forward(self.embed(&[token], d)?, &[[p, p, p]], &mut caches, d)?;
                token = argmax(&out, d)?;
            }
        }
        let decode = decode_start.elapsed().as_secs_f64();
        let text = self
            .tokenizer
            .decode(&tokens, true)
            .map_err(|e| Error::Model(e.to_string()))?;
        Ok(OcrOutput {
            text,
            tokens,
            prompt_tokens: ids.len(),
            stopped,
            timings: [
                pre,
                vision_time,
                prefill,
                decode,
                start.elapsed().as_secs_f64(),
            ],
        })
    }
}
fn argmax(a: &Array, d: Device) -> Result<u32> {
    let a = a.astype(Dtype::F32, d)?;
    a.eval()?;
    let bytes = a.to_bytes()?;
    let mut best = None;
    for (i, c) in bytes.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes(
            c.try_into()
                .map_err(|_| Error::Model("invalid logits bytes".into()))?,
        );
        if !v.is_finite() {
            return Err(Error::Model(
                "non-finite OCR logits; refusing decode".into(),
            ));
        }
        if best.is_none_or(|(_, old)| v > old) {
            best = Some((i as u32, v));
        }
    }
    best.map(|(i, _)| i)
        .ok_or_else(|| Error::Model("empty logits".into()))
}
fn positions(seq: usize, first: usize, gh: usize, gw: usize) -> Result<(Vec<[i64; 3]>, i64)> {
    let count = gh
        .checked_mul(gw)
        .ok_or_else(|| Error::Model("grid overflow".into()))?;
    if gh == 0 || gw == 0 || first + count > seq {
        return Err(Error::Model("invalid OCR position grid".into()));
    }
    let mut p: Vec<_> = (0..first).map(|i| [i as i64; 3]).collect();
    for h in 0..gh {
        for w in 0..gw {
            p.push([first as i64, (first + h) as i64, (first + w) as i64]);
        }
    }
    let tail_start = first + gh.max(gw);
    for i in 0..seq - first - count {
        p.push([(tail_start + i) as i64; 3]);
    }
    let next = (tail_start + seq - first - count) as i64;
    Ok((p, next))
}
fn mrope(
    pos: &[[i64; 3]],
    hd: usize,
    theta: f32,
    sections: &[usize],
) -> Result<(Vec<f32>, Vec<f32>)> {
    if sections.len() != 3 || sections.iter().sum::<usize>() * 2 != hd {
        return Err(Error::Model("invalid MRoPE sections".into()));
    }
    let mut c = Vec::with_capacity(pos.len() * hd);
    let mut s = Vec::with_capacity(pos.len() * hd);
    for p in pos {
        for j in 0..hd {
            let half = j % (hd / 2);
            let axis = if half < sections.first().copied().unwrap_or(0) {
                0
            } else if half < sections.iter().take(2).sum() {
                1
            } else {
                2
            };
            let position = p
                .get(axis)
                .copied()
                .ok_or_else(|| Error::Model("MRoPE axis missing".into()))?;
            let phase = position as f32 * theta.powf(-((2 * half) as f32) / hd as f32);
            c.push(phase.cos());
            s.push(phase.sin());
        }
    }
    Ok((c, s))
}
fn rotary(x: &Array, c: &Array, s: &Array, d: Device) -> Result<Array> {
    let shape = x.shape();
    let hd = shape
        .last()
        .copied()
        .ok_or_else(|| Error::Model("empty rotary shape".into()))?;
    let mut lo = vec![0; shape.len()];
    let mut hi = shape.clone();
    let stride = vec![1; shape.len()];
    let last = shape.len() - 1;
    *hi.get_mut(last)
        .ok_or_else(|| Error::Model("rotary shape".into()))? = hd / 2;
    let a = x.slice(&lo, &hi, &stride, d)?;
    *lo.get_mut(last)
        .ok_or_else(|| Error::Model("rotary shape".into()))? = hd / 2;
    let b = x.slice(&lo, &shape, &stride, d)?;
    let rot = rmlx_mlx::concatenate(&[&rmlx_mlx::negative(&b, d)?, &a], last as i32, d)?;
    rmlx_mlx::add(
        &rmlx_mlx::multiply(x, c, d)?,
        &rmlx_mlx::multiply(&rot, s, d)?,
        d,
    )
}
