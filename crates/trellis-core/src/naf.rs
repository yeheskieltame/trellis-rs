//! NAF feature upsampler (`valeoai/NAF`, Apache 2.0): sharpens DINOv3 patch features with the
//! image itself as a guide. Pixal3D uses it. Weights: `naf.safetensors`, built into the binary.
//!
//! The original upsamples the whole map (1024 channels at 1024x1024 is 4 GB). Only the pixels a
//! voxel projects to are ever read, so this computes just those.

use mlx_rs::{fast, ops, Array, Dtype};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::nn::silu;
use crate::weights::Weights;
use crate::Result;

const DIM: i32 = 256;
const HEADS: usize = 4;
const HEAD: usize = DIM as usize / HEADS;
const GROUPS: i32 = 8;
/// Window of low resolution cells each pixel looks at.
const KERNEL: usize = 9;

struct Conv {
    w: Array,
    b: Array,
    k: i32,
}

impl Conv {
    fn load(w: &Weights) -> Result<Self> {
        // PyTorch [out, in, kh, kw] -> MLX [out, kh, kw, in].
        let weight = w.get_as("weight", Dtype::Float32)?.transpose_axes(&[0, 2, 3, 1])?;
        Ok(Self { k: weight.dim(1), w: weight, b: w.get_as("bias", Dtype::Float32)? })
    }

    /// `x`: `[1, H, W, C]`, reflect padding.
    fn forward(&self, x: &Array) -> Result<Array> {
        let mut x = x.clone();
        if self.k == 3 {
            for axis in [1, 2] {
                let n = x.dim(axis);
                let first = x.take_axis(Array::from_slice(&[1i32], &[1]), axis)?;
                let last = x.take_axis(Array::from_slice(&[n - 2], &[1]), axis)?;
                x = ops::concatenate(&[&first, &x, &last], axis)?;
            }
        }
        Ok(ops::conv2d(&x, &self.w, None, None, None, None)? + &self.b)
    }
}

struct GroupNorm {
    w: Array,
    b: Array,
}

impl GroupNorm {
    fn load(w: &Weights) -> Result<Self> {
        Ok(Self { w: w.get_as("weight", Dtype::Float32)?, b: w.get_as("bias", Dtype::Float32)? })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let s = x.shape().to_vec();
        // One row per group, so this is a layer norm over pixels and the group's channels.
        let g = x.reshape(&[-1, GROUPS, s[3] / GROUPS])?.transpose_axes(&[1, 0, 2])?.reshape(&[GROUPS, -1])?;
        let g = fast::layer_norm(&g, None, None, 1e-5)?;
        let y = g.reshape(&[GROUPS, -1, s[3] / GROUPS])?.transpose_axes(&[1, 0, 2])?.reshape(&s)?;
        Ok(&(&y * &self.w) + &self.b)
    }
}

struct Encoder {
    first: Conv,
    blocks: Vec<(GroupNorm, Conv, GroupNorm, Conv)>,
}

impl Encoder {
    fn load(w: &Weights) -> Result<Self> {
        let block = |i: usize| -> Result<_> {
            let b = w.sub(i.to_string());
            Ok((
                GroupNorm::load(&b.sub("norm1"))?,
                Conv::load(&b.sub("conv1"))?,
                GroupNorm::load(&b.sub("norm2"))?,
                Conv::load(&b.sub("conv2"))?,
            ))
        };
        Ok(Self { first: Conv::load(&w.sub("0"))?, blocks: vec![block(1)?, block(2)?] })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut x = self.first.forward(x)?;
        for (n1, c1, n2, c2) in &self.blocks {
            x = c1.forward(&silu(&n1.forward(&x)?)?)?;
            x = c2.forward(&silu(&n2.forward(&x)?)?)?;
            // Each activation is 0.5 GB at 1024x1024: free it before the next one.
            x.eval()?;
        }
        Ok(x)
    }
}

pub struct Naf {
    pixel: Encoder,
    context: Encoder,
    periods: Vec<f32>,
}

/// Mean over `f x f` blocks of `[1, H, W, C]`.
fn pool(x: &Array, f: i32) -> Result<Array> {
    if f == 1 {
        return Ok(x.clone());
    }
    let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3));
    Ok(x.reshape(&[1, h / f, f, w / f, f, c])?.mean_axes(&[2, 4], false)?)
}

impl Naf {
    pub fn new() -> Result<Self> {
        Self::from_weights(&Weights::from_bytes(include_bytes!("naf.safetensors"))?)
    }

    fn from_weights(w: &Weights) -> Result<Self> {
        let w = w.sub("image_encoder");
        let periods = w.get_as("rope.periods", Dtype::Float32)?;
        periods.eval()?;
        Ok(Self {
            pixel: Encoder::load(&w.sub("encoder"))?,
            context: Encoder::load(&w.sub("sem_encoder"))?,
            periods: periods.as_slice::<f32>().to_vec(),
        })
    }

    /// Features of the `out x out` upsampled map at `pixels` (`(row, column)`).
    /// `rgb`: `size x size`, `feats`: `[n * n, C]` patch features in row order.
    /// Returns `C` values per pixel.
    pub fn sample(&self, rgb: &[u8], size: i32, feats: &[f32], n: usize, out: i32, pixels: &[(u32, u32)]) -> Result<Vec<f32>> {
        let image: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0).collect();
        let x = Array::from_slice(&image, &[1, size, size, 3]);
        let x = ops::concatenate(&[&self.pixel.forward(&x)?, &self.context.forward(&x)?], -1)?;
        let x = pool(&x, size / out)?;
        x.eval()?;
        let x = self.rope(&x.reshape(&[out, out, HEADS as i32, HEAD as i32])?, out)?.reshape(&[1, out, out, DIM])?;
        let keys = pool(&x, out / n as i32)?.reshape(&[-1, DIM])?;
        // Neighbouring voxels read the same pixels.
        let mut ids = FxHashMap::default();
        let mut unique = Vec::new();
        let slot: Vec<usize> = pixels
            .iter()
            .map(|&p| {
                *ids.entry(p).or_insert_with(|| {
                    unique.push(p);
                    unique.len() - 1
                })
            })
            .collect();
        let at: Vec<i32> = unique.iter().map(|&(r, c)| r as i32 * out + c as i32).collect();
        let queries = x.reshape(&[-1, DIM])?.take_axis(Array::from_slice(&at, &[at.len() as i32]), 0)?;
        mlx_rs::transforms::eval([&keys, &queries])?;
        let (keys, queries) = (keys.as_slice::<f32>(), queries.as_slice::<f32>());

        let channels = feats.len() / (n * n);
        let cell = out as usize / n;
        let mut made = vec![0f32; unique.len() * channels];
        made.par_chunks_mut(channels).enumerate().for_each(|(i, o)| {
            let (r, c) = unique[i];
            // The window keeps its size at the border by sliding inwards.
            let start = |p: u32| (p as usize / cell).saturating_sub(KERNEL / 2).min(n - KERNEL);
            let (r0, c0) = (start(r), start(c));
            let q = &queries[i * DIM as usize..][..DIM as usize];
            for h in 0..HEADS {
                let mut w = [0f32; KERNEL * KERNEL];
                for (j, w) in w.iter_mut().enumerate() {
                    let k = (r0 + j / KERNEL) * n + c0 + j % KERNEL;
                    let k = &keys[k * DIM as usize + h * HEAD..][..HEAD];
                    *w = q[h * HEAD..][..HEAD].iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (HEAD as f32).sqrt();
                }
                let top = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                w.iter_mut().for_each(|w| *w = (*w - top).exp());
                let sum: f32 = w.iter().sum();
                let part = channels / HEADS;
                let o = &mut o[h * part..][..part];
                for (j, w) in w.iter().enumerate() {
                    let v = (r0 + j / KERNEL) * n + c0 + j % KERNEL;
                    let v = &feats[v * channels + h * part..][..part];
                    o.iter_mut().zip(v).for_each(|(o, v)| *o += w / sum * v);
                }
            }
        });
        let mut result = Vec::with_capacity(pixels.len() * channels);
        slot.iter().for_each(|&s| result.extend_from_slice(&made[s * channels..][..channels]));
        Ok(result)
    }

    /// Axial RoPE over `[out, out, heads, 64]`: the first 16 angles follow the row, the rest the column.
    fn rope(&self, x: &Array, out: i32) -> Result<Array> {
        let quarter = self.periods.len();
        let table = |f: fn(f32) -> f32| -> Array {
            let t: Vec<f32> = (0..out)
                .flat_map(|i| {
                    let p = 2.0 * ((i as f32 + 0.5) / out as f32) - 1.0;
                    self.periods.iter().map(move |d| f(2.0 * std::f32::consts::PI * p / d))
                })
                .collect();
            Array::from_slice(&t, &[out, quarter as i32])
        };
        let spread = |t: Array| -> Result<Array> {
            let q = quarter as i32;
            let shape = [out, out, 1, q];
            let row = ops::broadcast_to(&t.reshape(&[out, 1, 1, q])?, &shape)?;
            let col = ops::broadcast_to(&t.reshape(&[1, out, 1, q])?, &shape)?;
            Ok(ops::concatenate(&[&row, &col], -1)?)
        };
        let (cos, sin) = (spread(table(f32::cos))?, spread(table(f32::sin))?);
        let h = x.split_equal(2, -1)?;
        let a = &(&h[0] * &cos) - &(&h[1] * &sin);
        let b = &(&h[1] * &cos) + &(&h[0] * &sin);
        Ok(ops::concatenate(&[&a, &b], -1)?)
    }
}
