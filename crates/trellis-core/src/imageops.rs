//! Image preprocessing that reproduces TRELLIS.2's Pillow pipeline exactly.

use anyhow::{bail, Context};
use std::path::Path;

use crate::Result;

/// An 8-bit image with interleaved channels (3 = RGB, 4 = RGBA).
#[derive(Clone)]
pub struct Image8 {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

impl Image8 {
    pub fn open(path: &Path) -> Result<Self> {
        let img = image::open(path).with_context(|| format!("opening {}", path.display()))?;
        Ok(if img.color().has_alpha() {
            let rgba = img.to_rgba8();
            Self { width: rgba.width() as usize, height: rgba.height() as usize, channels: 4, data: rgba.into_raw() }
        } else {
            let rgb = img.to_rgb8();
            Self { width: rgb.width() as usize, height: rgb.height() as usize, channels: 3, data: rgb.into_raw() }
        })
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        let color = if self.channels == 4 { image::ExtendedColorType::Rgba8 } else { image::ExtendedColorType::Rgb8 };
        image::save_buffer(path, &self.data, self.width as u32, self.height as u32, color)?;
        Ok(())
    }

    /// `Image.convert("RGB")`: drops alpha (no compositing), expands grey.
    pub fn to_rgb(&self) -> Image8 {
        let data = match self.channels {
            3 => self.data.clone(),
            4 => self.data.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect(),
            _ => self.data.iter().step_by(self.channels).flat_map(|&v| [v, v, v]).collect(),
        };
        Image8 { width: self.width, height: self.height, channels: 3, data }
    }

    /// True when the image has an alpha channel that is not fully opaque.
    pub fn has_alpha(&self) -> bool {
        self.channels == 4 && self.data.as_chunks::<4>().0.iter().any(|p| p[3] != 255)
    }
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's resampling filters (`Image.Resampling`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn eval(self, x: f64) -> f64 {
        match self {
            Filter::Bilinear => {
                let x = x.abs();
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Filter::Bicubic => {
                const A: f64 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            Filter::Lanczos => lanczos(x),
        }
    }
}

fn lanczos(x: f64) -> f64 {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    }
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Pillow's `precompute_coeffs` + `normalize_coeffs_8bpc`: per output pixel the
/// first input index and the fixed-point weights.
fn coeffs(in_size: usize, out_size: usize, filter: Filter) -> Vec<(usize, Vec<i32>)> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ss = 1.0 / filterscale;
    (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
            let mut k: Vec<f64> = (xmin..xmax).map(|x| filter.eval((x as f64 - center + 0.5) * ss)).collect();
            let ww: f64 = k.iter().sum();
            if ww != 0.0 {
                k.iter_mut().for_each(|v| *v /= ww);
            }
            let one = (1u64 << PRECISION_BITS) as f64;
            let ki = k.iter().map(|&v| if v < 0.0 { (-0.5 + v * one) as i32 } else { (0.5 + v * one) as i32 }).collect();
            (xmin, ki)
        })
        .collect()
}

fn clip8(v: i64) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

fn resample_pass(src: &[u8], w: usize, h: usize, c: usize, out_w: usize, horizontal: bool, filter: Filter) -> Vec<u8> {
    // Horizontal: rows of length w -> out_w. Vertical: treat columns.
    let (in_len, lines) = if horizontal { (w, h) } else { (h, w) };
    let k = coeffs(in_len, out_w, filter);
    let (ow, oh) = if horizontal { (out_w, h) } else { (w, out_w) };
    let mut out = vec![0u8; ow * oh * c];
    let at = |line: usize, i: usize, ch: usize| -> u8 {
        if horizontal {
            src[(line * w + i) * c + ch]
        } else {
            src[(i * w + line) * c + ch]
        }
    };
    for line in 0..lines {
        for (o, (xmin, kk)) in k.iter().enumerate() {
            for ch in 0..c {
                let mut ss: i64 = 1 << (PRECISION_BITS - 1);
                for (x, &wgt) in kk.iter().enumerate() {
                    ss += at(line, xmin + x, ch) as i64 * wgt as i64;
                }
                let idx = if horizontal { (line * ow + o) * c + ch } else { (o * ow + line) * c + ch };
                out[idx] = clip8(ss);
            }
        }
    }
    out
}

fn muldiv255(a: u8, b: u8) -> u8 {
    let tmp = a as u32 * b as u32 + 128;
    (((tmp >> 8) + tmp) >> 8) as u8
}

/// `Image.resize(size, filter)` for 8-bit L, RGB and RGBA images, including
/// Pillow's premultiplied-alpha round trip for RGBA.
pub fn resize(img: &Image8, out_w: usize, out_h: usize, filter: Filter) -> Image8 {
    let c = img.channels;
    let mut data = img.data.clone();
    if c == 4 {
        for p in data.as_chunks_mut::<4>().0.iter_mut() {
            let a = p[3];
            for v in &mut p[..3] {
                *v = muldiv255(*v, a);
            }
        }
    }
    let (mut w, mut h) = (img.width, img.height);
    if out_w != w {
        data = resample_pass(&data, w, h, c, out_w, true, filter);
        w = out_w;
    }
    if out_h != h {
        data = resample_pass(&data, w, h, c, out_h, false, filter);
        h = out_h;
    }
    if c == 4 {
        for p in data.as_chunks_mut::<4>().0.iter_mut() {
            let a = p[3] as u32;
            if a != 0 && a != 255 {
                for v in &mut p[..3] {
                    *v = ((255 * *v as u32) / a).min(255) as u8;
                }
            }
        }
    }
    Image8 { width: w, height: h, channels: c, data }
}

/// `Image.resize(size, Image.LANCZOS)`.
pub fn resize_lanczos(img: &Image8, out_w: usize, out_h: usize) -> Image8 {
    resize(img, out_w, out_h, Filter::Lanczos)
}

/// Python's `round` (half to even).
fn round_half_even(v: f64) -> i64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
        (r - v.signum()) as i64
    } else {
        r as i64
    }
}

/// `Trellis2ImageTo3DPipeline.preprocess_image` after background removal:
/// crop a square around the alpha > 0.8 bounding box and premultiply onto black.
/// Input must be RGBA. Returns an RGB image.
pub fn crop_premultiply(rgba: &Image8, margin: f64) -> Result<Image8> {
    if rgba.channels != 4 {
        bail!("crop_premultiply needs an RGBA image");
    }
    let (w, h) = (rgba.width, rgba.height);
    let thr = (0.8f64 * 255.0) as f32; // alpha > 204.0
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if rgba.data[(y * w + x) * 4 + 3] as f32 > thr {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x0 == usize::MAX {
        bail!("the image has no opaque foreground (alpha > 0.8)");
    }
    let cx = (x0 + x1) as f64 / 2.0;
    let cy = (y0 + y1) as f64 / 2.0;
    let size = ((x1 - x0).max(y1 - y0) as f64 * margin) as i64;
    let half = (size / 2) as f64;
    let bx0 = round_half_even(cx - half);
    let by0 = round_half_even(cy - half);
    let bx1 = round_half_even(cx + half);
    let by1 = round_half_even(cy + half);
    let (ow, oh) = ((bx1 - bx0) as usize, (by1 - by0) as usize);
    let mut out = vec![0u8; ow * oh * 3];
    for oy in 0..oh {
        for ox in 0..ow {
            let (sx, sy) = (bx0 + ox as i64, by0 + oy as i64);
            if sx < 0 || sy < 0 || sx >= w as i64 || sy >= h as i64 {
                continue;
            }
            let p = &rgba.data[(sy as usize * w + sx as usize) * 4..][..4];
            let a = p[3] as f32 / 255.0;
            for c in 0..3 {
                let v = (p[c] as f32 / 255.0) * a;
                out[(oy * ow + ox) * 3 + c] = (v * 255.0) as u8;
            }
        }
    }
    Ok(Image8 { width: ow, height: oh, channels: 3, data: out })
}

/// Downscale so the longest side is at most 1024 (first step of `preprocess_image`).
pub fn limit_size(img: &Image8) -> Image8 {
    let max = img.width.max(img.height);
    let scale = (1024.0 / max as f64).min(1.0);
    if scale < 1.0 {
        resize_lanczos(img, (img.width as f64 * scale) as usize, (img.height as f64 * scale) as usize)
    } else {
        img.clone()
    }
}
