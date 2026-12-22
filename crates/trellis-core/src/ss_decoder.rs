//! `SparseStructureDecoder` (`ss_dec_conv3d_16l8_fp16`): dense 3D conv decoder
//! from the 8x16^3 structure latent to 64^3 occupancy logits. Channels-last.

use std::path::Path;

use mlx_rs::{fast, ops, Array, Dtype};

use crate::nn::silu;
use crate::weights::Weights;
use crate::Result;

struct Conv3d {
    /// `[Cout, kD, kH, kW, Cin]`.
    weight: Array,
    bias: Array,
    dtype: Dtype,
}

impl Conv3d {
    fn load(w: &Weights, dtype: Dtype) -> Result<Self> {
        let weight = w.get_as("weight", dtype)?.transpose_axes(&[0, 2, 3, 4, 1])?;
        Ok(Self { weight, bias: w.get_as("bias", dtype)?, dtype })
    }

    /// `x`: `[B, D, H, W, C]`.
    fn forward(&self, x: &Array) -> Result<Array> {
        let x = x.as_dtype(self.dtype)?;
        let y = ops::conv3d(&x, &self.weight, (1, 1, 1), (1, 1, 1), (1, 1, 1), 1)?;
        Ok(&y + &self.bias)
    }
}

/// `ChannelLayerNorm32` in channels-last layout: normalise the last axis in float32.
struct ChannelNorm {
    weight: Array,
    bias: Array,
}

impl ChannelNorm {
    fn load(w: &Weights) -> Result<Self> {
        Ok(Self { weight: w.get_as("weight", Dtype::Float32)?, bias: w.get_as("bias", Dtype::Float32)? })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let y = fast::layer_norm(x.as_dtype(Dtype::Float32)?, &self.weight, &self.bias, 1e-5)?;
        Ok(y.as_dtype(dt)?)
    }
}

struct ResBlock {
    norm1: ChannelNorm,
    conv1: Conv3d,
    norm2: ChannelNorm,
    conv2: Conv3d,
}

impl ResBlock {
    fn load(w: &Weights, dt: Dtype) -> Result<Self> {
        Ok(Self {
            norm1: ChannelNorm::load(&w.sub("norm1"))?,
            conv1: Conv3d::load(&w.sub("conv1"), dt)?,
            norm2: ChannelNorm::load(&w.sub("norm2"))?,
            conv2: Conv3d::load(&w.sub("conv2"), dt)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.conv1.forward(&silu(&self.norm1.forward(x)?)?)?;
        let h = self.conv2.forward(&silu(&self.norm2.forward(&h)?)?)?;
        Ok(&h + x)
    }
}

enum Stage {
    Res(ResBlock),
    Up(Conv3d),
}

pub struct SsDecoder {
    input_layer: Conv3d,
    middle: Vec<ResBlock>,
    blocks: Vec<Stage>,
    out_norm: ChannelNorm,
    out_conv: Conv3d,
    dtype: Dtype,
}

/// `pixel_shuffle_3d(x, 2)` for channels-last `[B, H, W, D, C]`:
/// `out[b, 2h+i, 2w+j, 2d+k, c] = in[b, h, w, d, 8c + 4i + 2j + k]`.
fn pixel_shuffle_3d(x: &Array) -> Result<Array> {
    let s = x.shape().to_vec();
    let (b, h, w, d, c) = (s[0], s[1], s[2], s[3], s[4] / 8);
    Ok(x.reshape(&[b, h, w, d, c, 2, 2, 2])?.transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])?.reshape(&[b, 2 * h, 2 * w, 2 * d, c])?)
}

impl SsDecoder {
    pub fn from_file(weights: &Path, fp16: bool) -> Result<Self> {
        let w = Weights::load(weights)?;
        let dt = if fp16 { Dtype::Float16 } else { Dtype::Float32 };
        let middle = (0..2).map(|i| ResBlock::load(&w.sub(format!("middle_block.{i}")), dt)).collect::<Result<_>>()?;
        let mut blocks = Vec::new();
        for i in 0..8 {
            let bw = w.sub(format!("blocks.{i}"));
            blocks.push(if bw.contains("conv.weight") {
                Stage::Up(Conv3d::load(&bw.sub("conv"), dt)?)
            } else {
                Stage::Res(ResBlock::load(&bw, dt)?)
            });
        }
        Ok(Self {
            input_layer: Conv3d::load(&w.sub("input_layer"), Dtype::Float32)?,
            middle,
            blocks,
            out_norm: ChannelNorm::load(&w.sub("out_layer.0"))?,
            out_conv: Conv3d::load(&w.sub("out_layer.2"), Dtype::Float32)?,
            dtype: dt,
        })
    }

    /// `z`: `[1, 16, 16, 16, 8]` (channels last). Returns `[64, 64, 64]` float32 logits.
    pub fn forward(&self, z: &Array) -> Result<Array> {
        let mut h = self.input_layer.forward(z)?.as_dtype(self.dtype)?;
        for b in &self.middle {
            h = b.forward(&h)?;
        }
        for s in &self.blocks {
            h = match s {
                Stage::Res(r) => r.forward(&h)?,
                Stage::Up(c) => pixel_shuffle_3d(&c.forward(&h)?)?,
            };
        }
        let h = h.as_dtype(Dtype::Float32)?;
        let h = self.out_conv.forward(&silu(&self.out_norm.forward(&h)?)?)?;
        Ok(h.reshape(&[64, 64, 64])?)
    }
}

/// Occupied voxels at resolution `res` (any-pooled from 64^3), in C order `(x, y, z)`.
pub fn occupancy_coords(logits: &Array, res: i32) -> Result<Vec<[i32; 3]>> {
    let occ = logits.gt(Array::from_f32(0.0))?;
    occ.eval()?;
    let src: &[bool] = occ.as_slice();
    let ratio = 64 / res;
    let mut out = Vec::new();
    for x in 0..res {
        for y in 0..res {
            for z in 0..res {
                let mut any = false;
                'blk: for i in 0..ratio {
                    for j in 0..ratio {
                        for k in 0..ratio {
                            let (gx, gy, gz) = (x * ratio + i, y * ratio + j, z * ratio + k);
                            if src[((gx * 64 + gy) * 64 + gz) as usize] {
                                any = true;
                                break 'blk;
                            }
                        }
                    }
                }
                if any {
                    out.push([x, y, z]);
                }
            }
        }
    }
    Ok(out)
}
