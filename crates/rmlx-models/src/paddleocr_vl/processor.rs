//! Native RGB decode, dynamic resize, normalization and row-major patches.
use rmlx_core::error::{Error, Result};
use serde::Deserialize;
use std::path::Path;
#[derive(Deserialize)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "deserialize image processor config flags verbatim"
)]
pub(super) struct Processor {
    min_pixels: usize,
    max_pixels: usize,
    patch_size: usize,
    merge_size: usize,
    temporal_patch_size: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    rescale_factor: f32,
    do_convert_rgb: bool,
    do_normalize: bool,
    do_rescale: bool,
    do_resize: bool,
    resample: u32,
}
impl Processor {
    pub(super) fn load(dir: &Path) -> Result<Self> {
        let p: Self = serde_json::from_slice(
            &std::fs::read(dir.join("preprocessor_config.json"))
                .map_err(|e| Error::Loader(e.to_string()))?,
        )
        .map_err(|e| Error::Loader(e.to_string()))?;
        if p.temporal_patch_size != 1
            || p.patch_size != 14
            || p.merge_size != 2
            || !p.do_convert_rgb
            || !p.do_normalize
            || !p.do_rescale
            || !p.do_resize
            || p.resample != 3
            || p.min_pixels == 0
            || p.max_pixels > 1003520
            || p.min_pixels > p.max_pixels
            || p.image_std.iter().any(|s| *s <= 0.0)
        {
            return Err(Error::Model(
                "unsupported PaddleOCR image processor settings".into(),
            ));
        }
        Ok(p)
    }
    pub(super) fn prepare(&self, bytes: &[u8]) -> Result<(Vec<f32>, usize, usize)> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| Error::Model(format!("image decode: {e}")))?
            .to_rgb8();
        if u64::from(img.width()) * u64::from(img.height()) > 40_000_000 {
            return Err(Error::Model("image exceeds 40 megapixels".into()));
        }
        let (h, w) = smart_resize(
            img.height() as usize,
            img.width() as usize,
            self.patch_size * self.merge_size,
            self.min_pixels,
            self.max_pixels,
        )?;
        let resized = image::imageops::resize(
            &img,
            w as u32,
            h as u32,
            image::imageops::FilterType::CatmullRom,
        );
        let (gh, gw) = (h / self.patch_size, w / self.patch_size);
        let mut patches = Vec::with_capacity(h * w * 3);
        for y in 0..gh {
            for x in 0..gw {
                for c in 0..3 {
                    for py in 0..self.patch_size {
                        for px in 0..self.patch_size {
                            let pixel = resized.get_pixel(
                                (x * self.patch_size + px) as u32,
                                (y * self.patch_size + py) as u32,
                            );
                            let value = f32::from(
                                *pixel
                                    .0
                                    .get(c)
                                    .ok_or_else(|| Error::Model("RGB channel absent".into()))?,
                            );
                            let mean = *self
                                .image_mean
                                .get(c)
                                .ok_or_else(|| Error::Model("mean channel absent".into()))?;
                            let std = *self
                                .image_std
                                .get(c)
                                .ok_or_else(|| Error::Model("std channel absent".into()))?;
                            patches.push((value * self.rescale_factor - mean) / std);
                        }
                    }
                }
            }
        }
        Ok((patches, gh, gw))
    }
}
pub(super) fn smart_resize(
    mut h: usize,
    mut w: usize,
    factor: usize,
    min: usize,
    max: usize,
) -> Result<(usize, usize)> {
    if h == 0 || w == 0 || factor == 0 {
        return Err(Error::Model("invalid image dimensions".into()));
    }
    if h < factor {
        w = (w as f64 * factor as f64 / h as f64).round_ties_even() as usize;
        h = factor;
    }
    if w < factor {
        h = (h as f64 * factor as f64 / w as f64).round_ties_even() as usize;
        w = factor;
    }
    if h.max(w) as f64 / h.min(w) as f64 > 200.0 {
        return Err(Error::Model("image aspect ratio exceeds 200".into()));
    }
    let mut hb = (h as f64 / factor as f64).round_ties_even() as usize * factor;
    let mut wb = (w as f64 / factor as f64).round_ties_even() as usize * factor;
    if hb * wb > max {
        let beta = (h as f64 * w as f64 / max as f64).sqrt();
        hb = (h as f64 / beta / factor as f64).floor() as usize * factor;
        wb = (w as f64 / beta / factor as f64).floor() as usize * factor;
    } else if hb * wb < min {
        let beta = (min as f64 / (h as f64 * w as f64)).sqrt();
        hb = (h as f64 * beta / factor as f64).ceil() as usize * factor;
        wb = (w as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    if hb == 0 || wb == 0 {
        return Err(Error::Model("resized image has empty dimension".into()));
    }
    Ok((hb, wb))
}
