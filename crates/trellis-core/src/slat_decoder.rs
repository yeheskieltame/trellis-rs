//! `SparseUnetVaeDecoder` / `FlexiDualGridVaeDecoder` with ConvNeXt and C2S blocks.
//!
//! The shape decoder predicts the subdivision of every upsampling stage; the
//! texture decoder reuses those subdivisions (`guide_subs`) so both decoders
//! produce the same voxels.

use std::path::Path;

use anyhow::{bail, Context};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{fast, ops, Array, Dtype};
use serde::Deserialize;

use crate::nn::{silu, LayerNorm, Linear};
use crate::sparse::{channel_to_spatial, profile, SparseTensor, Subdivision};
use crate::spconv::SparseConv3d;
use crate::weights::Weights;
use crate::Result;

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    #[serde(default)]
    pub resolution: Option<i32>,
    #[serde(default)]
    pub out_channels: Option<i32>,
    pub model_channels: Vec<i32>,
    pub latent_channels: i32,
    pub num_blocks: Vec<usize>,
    pub block_type: Vec<String>,
    pub up_block_type: Vec<String>,
    #[serde(default)]
    pub use_fp16: bool,
    #[serde(default = "yes")]
    pub pred_subdiv: bool,
    #[serde(default = "half")]
    pub voxel_margin: f32,
}

fn yes() -> bool {
    true
}
fn half() -> f32 {
    0.5
}

#[derive(Deserialize)]
struct ConfigFile {
    name: String,
    args: DecoderConfig,
}

/// Voxels one step works on at a time. The finest grid has millions of them, and widening all at once took
/// 9 GB, which a 16 GB Mac can only swap.
const ROWS: i32 = 1 << 20;

/// `f` for every row of `x` on its own, a slice of rows at a time.
fn by_rows(x: &Array, f: impl Fn(&Array) -> Result<Array>) -> Result<Array> {
    let n = x.dim(0);
    if n <= ROWS {
        return f(x);
    }
    let mut done = Vec::new();
    for from in (0..n).step_by(ROWS as usize) {
        let part = f(&x.index((from..(from + ROWS).min(n), ..)))?;
        part.eval()?;
        done.push(part);
    }
    Ok(ops::concatenate(&done, 0)?)
}

struct ConvNeXt {
    conv: SparseConv3d,
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl ConvNeXt {
    fn load(w: &Weights, dt: Dtype) -> Result<Self> {
        Ok(Self {
            conv: SparseConv3d::load(&w.sub("conv"), dt)?,
            norm: LayerNorm::load(&w.sub("norm"), 1e-6)?,
            fc1: Linear::load(&w.sub("mlp.0"), dt)?,
            fc2: Linear::load(&w.sub("mlp.2"), dt)?,
        })
    }

    fn forward(&self, x: &SparseTensor) -> Result<SparseTensor> {
        let h = self.conv.forward(x)?.feats;
        let h = profile::time(
            || format!("convnext norm+mlp r{}", x.layout.res),
            || {
                let h = by_rows(&h, |h| self.fc2.forward(&silu(&self.fc1.forward(&self.norm.forward(h)?)?)?))?;
                Ok(&h + &x.feats)
            },
        )?;
        Ok(x.replace(h))
    }
}

/// `SparseResBlockC2S3d`: 2x upsampling by channel-to-space rearrangement.
struct C2SBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    conv1: SparseConv3d,
    conv2: SparseConv3d,
    to_subdiv: Option<Linear>,
    in_channels: i32,
    out_channels: i32,
}

impl C2SBlock {
    fn load(w: &Weights, in_ch: i32, out_ch: i32, pred_subdiv: bool, dt: Dtype) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::load(&w.sub("norm1"), 1e-6)?,
            norm2: LayerNorm::plain(1e-6),
            conv1: SparseConv3d::load(&w.sub("conv1"), dt)?,
            conv2: SparseConv3d::load(&w.sub("conv2"), dt)?,
            to_subdiv: if pred_subdiv { Some(Linear::load(&w.sub("to_subdiv"), dt)?) } else { None },
            in_channels: in_ch,
            out_channels: out_ch,
        })
    }

    fn forward(&self, x: &SparseTensor, guide: Option<&Subdivision>) -> Result<(SparseTensor, Subdivision)> {
        let sub = match (guide, &self.to_subdiv) {
            (Some(g), _) => g.clone(),
            (None, Some(l)) => Subdivision::from_logits(&l.forward(&x.feats)?)?,
            (None, None) => bail!("decoder without subdivision prediction needs guide subdivisions"),
        };
        let res = x.layout.res;
        // One name for every step, so that the arrays of the step before are free again.
        let mut h = profile::time(|| format!("c2s norm1 r{res}"), || by_rows(&x.feats, |f| silu(&self.norm1.forward(f)?)))?;
        h = self.conv1.forward(&x.replace(h))?.feats;
        h.eval()?;
        let (child, idx) = profile::time(|| format!("c2s layout (cpu) r{res}"), || Ok(channel_to_spatial(&x.layout, &sub)))?;
        let n = x.len() as i32;
        h = h.reshape(&[n * 8, self.out_channels])?;
        h = profile::time(
            || format!("c2s rearrange+norm2 r{res}"),
            || {
                let h = by_rows(&idx.reshape(&[-1, 1])?, |i| silu(&self.norm2.forward(&h.take_axis(i.reshape(&[-1])?, 0)?)?))?;
                h.eval()?;
                Ok(h)
            },
        )?;
        h = self.conv2.forward(&SparseTensor::new(child.clone(), h))?.feats;
        h.eval()?;
        let out = profile::time(
            || format!("c2s skip r{res}"),
            || {
                let xs = x.feats.reshape(&[n * 8, self.in_channels / 8])?.take_axis(&idx, 0)?;
                let rep = self.out_channels / (self.in_channels / 8);
                let m = xs.dim(0);
                let skip = ops::broadcast_to(xs.expand_dims(-1)?, &[m, self.in_channels / 8, rep])?.reshape(&[m, self.out_channels])?;
                Ok(&h + &skip)
            },
        )?;
        Ok((SparseTensor::new(child, out), sub))
    }
}

pub struct SlatDecoder {
    pub cfg: DecoderConfig,
    pub kind: String,
    dtype: Dtype,
    from_latent: Linear,
    levels: Vec<Vec<ConvNeXt>>,
    ups: Vec<C2SBlock>,
    output_layer: Linear,
}

/// Decoded output plus the subdivisions used at each upsampling stage.
pub struct Decoded {
    pub out: SparseTensor,
    pub subs: Vec<Subdivision>,
}

impl SlatDecoder {
    pub fn read_config(config: &Path) -> Result<(String, DecoderConfig)> {
        let text = std::fs::read_to_string(config)?;
        let file: ConfigFile = serde_json::from_str(&text).with_context(|| format!("parsing {}", config.display()))?;
        Ok((file.name, file.args))
    }

    pub fn from_files(config: &Path, weights: &Path) -> Result<Self> {
        let (name, cfg) = Self::read_config(config)?;
        Self::load(name, cfg, &Weights::load(weights)?)
    }

    pub fn load(kind: String, cfg: DecoderConfig, w: &Weights) -> Result<Self> {
        let dt = if cfg.use_fp16 { Dtype::Float16 } else { Dtype::Float32 };
        for t in cfg.block_type.iter().chain(&cfg.up_block_type) {
            if t != "SparseConvNeXtBlock3d" && t != "SparseResBlockC2S3d" {
                bail!("unsupported decoder block {t}");
            }
        }
        let mut levels = Vec::new();
        let mut ups = Vec::new();
        let nlev = cfg.num_blocks.len();
        for i in 0..nlev {
            let lw = w.sub(format!("blocks.{i}"));
            let blocks = (0..cfg.num_blocks[i]).map(|j| ConvNeXt::load(&lw.sub(j.to_string()), dt)).collect::<Result<Vec<_>>>()?;
            if i + 1 < nlev {
                let j = cfg.num_blocks[i];
                ups.push(C2SBlock::load(&lw.sub(j.to_string()), cfg.model_channels[i], cfg.model_channels[i + 1], cfg.pred_subdiv, dt)?);
            }
            levels.push(blocks);
        }
        Ok(Self {
            from_latent: Linear::load(&w.sub("from_latent"), Dtype::Float32)?,
            output_layer: Linear::load(&w.sub("output_layer"), Dtype::Float32)?,
            levels,
            ups,
            dtype: dt,
            kind,
            cfg,
        })
    }

    /// Runs the decoder on a latent at the coarsest level.
    pub fn forward(&self, x: &SparseTensor, guide: Option<&[Subdivision]>) -> Result<Decoded> {
        let mut h = x.replace(self.from_latent.forward(&x.feats)?.as_dtype(self.dtype)?);
        let mut subs = Vec::new();
        for (i, blocks) in self.levels.iter().enumerate() {
            for b in blocks {
                h = b.forward(&h)?;
                h.feats.eval()?;
            }
            if let Some(up) = self.ups.get(i) {
                let (nh, sub) = up.forward(&h, guide.map(|g| &g[i]))?;
                h = nh;
                subs.push(sub);
            }
            h.feats.eval()?;
        }
        let out = profile::time(
            || "output layer".into(),
            || by_rows(&h.feats, |f| self.output_layer.forward(&fast::layer_norm(f.as_dtype(Dtype::Float32)?, None, None, 1e-5)?)),
        )?;
        Ok(Decoded { out: h.replace(out), subs })
    }

    /// Coordinates after `times` upsampling stages (the cascade uses this to pick
    /// the high resolution token set).
    pub fn upsample_coords(&self, x: &SparseTensor, times: usize) -> Result<Vec<[i32; 3]>> {
        let mut h = x.replace(self.from_latent.forward(&x.feats)?.as_dtype(self.dtype)?);
        for (i, blocks) in self.levels.iter().enumerate() {
            if i == times {
                break;
            }
            for b in blocks {
                h = b.forward(&h)?;
                h.feats.eval()?;
            }
            h = self.ups[i].forward(&h, None)?.0;
            h.feats.eval()?;
        }
        Ok(h.layout.coords.clone())
    }
}

/// Splits the 7 shape-decoder channels into FlexiDualGrid fields.
pub struct DualGridFields {
    /// `[N, 3]` vertex offsets within each voxel.
    pub vertices: Vec<f32>,
    /// `[N, 3]` edge intersection flags.
    pub intersected: Vec<bool>,
    /// `[N]` quad split weights.
    pub quad_lerp: Vec<f32>,
}

pub fn dual_grid_fields(feats: &Array, voxel_margin: f32) -> Result<DualGridFields> {
    let f = feats.as_dtype(Dtype::Float32)?;
    let parts = f.split_at_indices(&[3, 6], 1)?;
    let verts = &ops::sigmoid(&parts[0])? * (1.0 + 2.0 * voxel_margin) - voxel_margin;
    let inter = parts[1].gt(Array::from_f32(0.0))?;
    let lerp = mlx_rs::nn::softplus(&parts[2])?;
    verts.eval()?;
    inter.eval()?;
    lerp.eval()?;
    Ok(DualGridFields {
        vertices: verts.as_slice::<f32>().to_vec(),
        intersected: inter.as_slice::<bool>().to_vec(),
        quad_lerp: lerp.as_slice::<f32>().to_vec(),
    })
}
