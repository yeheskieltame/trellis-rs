//! 3D rotary position embedding used by every TRELLIS.2 flow transformer.
//!
//! Matches `RotaryPositionEmbedder` / `SparseRotaryPositionEmbedder`: each of
//! the three axes gets `head_dim / 2 / 3` frequencies, the phases are
//! concatenated axis by axis, and the remaining pairs are padded with angle 0.
//! The rotation acts on adjacent channel pairs `(x[2i], x[2i+1])`.

use mlx_rs::{Array, Dtype};

use crate::Result;

pub struct Rope3d {
    /// `[N, head_dim / 2]` float32.
    pub cos: Array,
    /// `[N, head_dim / 2]` float32.
    pub sin: Array,
}

impl Rope3d {
    pub fn new(coords: &[[i32; 3]], head_dim: usize, rope_freq: (f32, f32)) -> Self {
        let pairs = head_dim / 2;
        let freq_dim = pairs / 3;
        let freqs: Vec<f32> = (0..freq_dim).map(|i| rope_freq.0 / rope_freq.1.powf(i as f32 / freq_dim as f32)).collect();
        let n = coords.len();
        let mut cos = vec![1f32; n * pairs];
        let mut sin = vec![0f32; n * pairs];
        for (row, c) in coords.iter().enumerate() {
            for axis in 0..3 {
                for (j, f) in freqs.iter().enumerate() {
                    let angle = c[axis] as f32 * f;
                    let k = row * pairs + axis * freq_dim + j;
                    cos[k] = angle.cos();
                    sin[k] = angle.sin();
                }
            }
        }
        let shape = [n as i32, pairs as i32];
        Self { cos: Array::from_slice(&cos, &shape), sin: Array::from_slice(&sin, &shape) }
    }

    /// Dense `res^3` grid in `meshgrid(indexing="ij")` order.
    pub fn dense_grid(res: i32, head_dim: usize, rope_freq: (f32, f32)) -> Self {
        let mut coords = Vec::with_capacity((res * res * res) as usize);
        for i in 0..res {
            for j in 0..res {
                for k in 0..res {
                    coords.push([i, j, k]);
                }
            }
        }
        Self::new(&coords, head_dim, rope_freq)
    }

    /// Rotates `x` of shape `[B, N, H, D]`; computed in float32, returned in `x`'s dtype.
    pub fn apply(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let s = x.shape().to_vec();
        let (b, n, h, d) = (s[0], s[1], s[2], s[3]);
        let xf = x.as_dtype(Dtype::Float32)?.reshape(&[b, n, h, d / 2, 2])?;
        let parts = xf.split_equal(2, -1)?;
        let x0 = parts[0].squeeze_axes(&[-1])?;
        let x1 = parts[1].squeeze_axes(&[-1])?;
        let cos = self.cos.reshape(&[1, n, 1, d / 2])?;
        let sin = self.sin.reshape(&[1, n, 1, d / 2])?;
        let o0 = &x0 * &cos - &x1 * &sin;
        let o1 = &x0 * &sin + &x1 * &cos;
        let out = mlx_rs::ops::stack(&[o0, o1], -1)?.reshape(&[b, n, h, d])?;
        Ok(if dt == Dtype::Float32 { out } else { out.as_dtype(dt)? })
    }
}
