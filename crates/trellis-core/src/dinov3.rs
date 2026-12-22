//! DINOv3 ViT-L/16 image encoder as used by TRELLIS.2 (`DinoV3FeatureExtractor`).
//!
//! Returns every token (CLS, 4 registers, patches) after the last layer,
//! normalised with a parameter-free LayerNorm (eps 1e-5). The model's own final
//! norm is deliberately not applied. See `docs/spec-dinov3.md`.

use std::path::Path;

use mlx_rs::{fast, ops, Array, Dtype};

use crate::nn::LayerNorm;
use crate::nn::Linear;
use crate::weights::Weights;
use crate::Result;

const DIM: i32 = 1024;
const HEADS: i32 = 16;
const HEAD_DIM: i32 = 64;
const PATCH: i32 = 16;
const REGISTERS: i32 = 4;
const ROPE_THETA: f64 = 100.0;

struct Layer {
    norm1: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ls1: Array,
    norm2: LayerNorm,
    up: Linear,
    down: Linear,
    ls2: Array,
}

impl Layer {
    fn load(w: &Weights, dt: Dtype) -> Result<Self> {
        let a = w.sub("attention");
        Ok(Self {
            norm1: LayerNorm::load(&w.sub("norm1"), 1e-5)?,
            q: Linear::load(&a.sub("q_proj"), dt)?,
            k: Linear::load(&a.sub("k_proj"), dt)?,
            v: Linear::load(&a.sub("v_proj"), dt)?,
            o: Linear::load(&a.sub("o_proj"), dt)?,
            ls1: w.get_as("layer_scale1.lambda1", dt)?,
            norm2: LayerNorm::load(&w.sub("norm2"), 1e-5)?,
            up: Linear::load(&w.sub("mlp.up_proj"), dt)?,
            down: Linear::load(&w.sub("mlp.down_proj"), dt)?,
            ls2: w.get_as("layer_scale2.lambda1", dt)?,
        })
    }

    fn forward(&self, x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        let (b, t) = (x.dim(0), x.dim(1));
        let h = self.norm1.forward(x)?;
        let heads = |a: Array| -> Result<Array> { Ok(a.reshape(&[b, t, HEADS, HEAD_DIM])?.transpose_axes(&[0, 2, 1, 3])?) };
        let q = rope(&heads(self.q.forward(&h)?)?, cos, sin)?;
        let k = rope(&heads(self.k.forward(&h)?)?, cos, sin)?;
        let v = heads(self.v.forward(&h)?)?;
        let a = fast::scaled_dot_product_attention(&q, &k, &v, 1.0 / (HEAD_DIM as f32).sqrt(), None, None)?;
        let a = a.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, t, DIM])?;
        let x = x + &(&self.o.forward(&a)? * &self.ls1);
        let h = self.norm2.forward(&x)?;
        let h = self.down.forward(&mlx_rs::nn::gelu(&self.up.forward(&h)?)?)?;
        Ok(&x + &(&h * &self.ls2))
    }
}

/// Half-split RoPE on the patch tokens only; the 5 prefix tokens pass through.
/// `x`: `[B, H, T, 64]`, `cos`/`sin`: `[N, 64]`.
fn rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let t = x.dim(2);
    let n = cos.dim(0);
    let parts = x.split_at_indices(&[t - n], 2)?;
    let (prefix, p) = (&parts[0], &parts[1]);
    let halves = p.split_equal(2, -1)?;
    let rot = ops::concatenate(&[&halves[1].negative()?, &halves[0]], -1)?;
    let p = &(p * cos) + &(&rot * sin);
    Ok(ops::concatenate(&[prefix, &p], 2)?)
}

pub struct DinoV3 {
    patch_w: Array,
    patch_b: Array,
    cls: Array,
    registers: Array,
    layers: Vec<Layer>,
    dtype: Dtype,
}

impl DinoV3 {
    pub fn from_file(weights: &Path) -> Result<Self> {
        let w = Weights::load(weights)?;
        let dt = Dtype::Float32;
        let e = w.sub("embeddings");
        // [1024, 3, 16, 16] -> [3*16*16, 1024] with (c, kh, kw) ordering.
        let patch_w = e.get_as("patch_embeddings.weight", dt)?.reshape(&[DIM, 3 * PATCH * PATCH])?.t();
        let layers = (0..24).map(|i| Layer::load(&w.sub(format!("layer.{i}")), dt)).collect::<Result<_>>()?;
        Ok(Self {
            patch_w,
            patch_b: e.get_as("patch_embeddings.bias", dt)?,
            cls: e.get_as("cls_token", dt)?,
            registers: e.get_as("register_tokens", dt)?,
            layers,
            dtype: dt,
        })
    }

    fn rope_tables(n: i32) -> (Array, Array) {
        let inv_freq: Vec<f64> = (0..16).map(|k| 1.0 / ROPE_THETA.powf(k as f64 * 4.0 / 64.0)).collect();
        let mut cos = Vec::with_capacity((n * n * 64) as usize);
        let mut sin = Vec::with_capacity((n * n * 64) as usize);
        for i in 0..n {
            for j in 0..n {
                let cy = 2.0 * ((i as f64 + 0.5) / n as f64) - 1.0;
                let cx = 2.0 * ((j as f64 + 0.5) / n as f64) - 1.0;
                let mut ang = Vec::with_capacity(32);
                ang.extend(inv_freq.iter().map(|f| (2.0 * std::f64::consts::PI * cy * f) as f32));
                ang.extend(inv_freq.iter().map(|f| (2.0 * std::f64::consts::PI * cx * f) as f32));
                for _ in 0..2 {
                    cos.extend(ang.iter().map(|a| a.cos()));
                    sin.extend(ang.iter().map(|a| a.sin()));
                }
            }
        }
        let shape = [n * n, 64];
        (Array::from_slice(&cos, &shape), Array::from_slice(&sin, &shape))
    }

    /// `pixels`: `S x S` RGB, row-major, values in `0..=255`. Returns `[1, 5 + (S/16)^2, 1024]`.
    pub fn encode(&self, pixels: &[u8], size: i32) -> Result<Array> {
        let n = size / PATCH;
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        // Patchify on the CPU into [N, 3*16*16] with (c, kh, kw) ordering.
        let mut patches = vec![0f32; (n * n * 3 * PATCH * PATCH) as usize];
        let s = size as usize;
        let p = PATCH as usize;
        for pi in 0..n as usize {
            for pj in 0..n as usize {
                let base = (pi * n as usize + pj) * 3 * p * p;
                for c in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            let (y, x) = (pi * p + ky, pj * p + kx);
                            let v = pixels[(y * s + x) * 3 + c] as f32 / 255.0;
                            patches[base + (c * p + ky) * p + kx] = (v - mean[c]) / std[c];
                        }
                    }
                }
            }
        }
        let patches = Array::from_slice(&patches, &[n * n, 3 * PATCH * PATCH]);
        let tokens = ops::addmm(&self.patch_b, &patches, &self.patch_w, 1.0, 1.0)?;
        let prefix = ops::concatenate(&[&self.cls.reshape(&[1, DIM])?, &self.registers.reshape(&[REGISTERS, DIM])?], 0)?;
        let mut h = ops::concatenate(&[&prefix, &tokens], 0)?.expand_dims(0)?.as_dtype(self.dtype)?;
        let (cos, sin) = Self::rope_tables(n);
        for l in &self.layers {
            h = l.forward(&h, &cos, &sin)?;
        }
        let out = fast::layer_norm(h.as_dtype(Dtype::Float32)?, None, None, 1e-5)?;
        out.eval()?;
        Ok(out)
    }
}
