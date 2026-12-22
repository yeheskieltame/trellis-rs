//! The flow-matching DiT shared by all three TRELLIS.2 generators.
//!
//! `SparseStructureFlowModel` (dense 16^3 grid) and `SLatFlowModel` (sparse
//! voxels, shape and texture) have identical blocks; for batch size one the
//! sparse model is a dense transformer whose RoPE positions come from the voxel
//! coordinates. Both run through [`FlowDit`].

use std::path::Path;

use anyhow::Context;
use mlx_rs::{fast, Array, Dtype};
use serde::Deserialize;

use crate::kernels;
use crate::nn::{gelu_tanh, scalar, silu, timestep_embedding, LayerNorm, Linear};
use crate::rope::Rope3d;
use crate::weights::Weights;
use crate::Result;

#[derive(Debug, Clone, Deserialize)]
pub struct FlowConfig {
    pub resolution: i32,
    pub in_channels: i32,
    pub out_channels: i32,
    pub model_channels: i32,
    pub cond_channels: i32,
    pub num_blocks: usize,
    pub num_heads: Option<i32>,
    #[serde(default = "default_head_channels")]
    pub num_head_channels: i32,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f32,
    #[serde(default)]
    pub pe_mode: Option<String>,
    #[serde(default)]
    pub share_mod: bool,
    #[serde(default)]
    pub qk_rms_norm: bool,
    #[serde(default)]
    pub qk_rms_norm_cross: bool,
    /// `proj` (Pixal3D): each token also gets the image features at its own pixel.
    #[serde(default)]
    pub image_attn_mode: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
}

fn default_head_channels() -> i32 {
    64
}
fn default_mlp_ratio() -> f32 {
    4.0
}

#[derive(Deserialize)]
struct ConfigFile {
    args: FlowConfig,
}

impl FlowConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let file: ConfigFile = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        Ok(file.args)
    }

    pub fn heads(&self) -> i32 {
        self.num_heads.unwrap_or(self.model_channels / self.num_head_channels)
    }

    pub fn head_dim(&self) -> i32 {
        self.model_channels / self.heads()
    }

    pub fn torso_dtype(&self) -> Dtype {
        match self.dtype.as_deref() {
            Some("bfloat16") | Some("bf16") => Dtype::Bfloat16,
            Some("float16") | Some("fp16") | Some("f16") => Dtype::Float16,
            _ => Dtype::Float32,
        }
    }
}

/// `MultiHeadRMSNorm`: `normalize(x) * gamma * sqrt(D)` in float32.
struct HeadRmsNorm {
    gamma: Array,
}

impl HeadRmsNorm {
    fn load(w: &Weights) -> Result<Self> {
        Ok(Self { gamma: w.get_as("gamma", Dtype::Float32)? })
    }

    /// `x`: `[B, N, H, D]`.
    fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        // normalize(x) * sqrt(D) == x / rms(x)
        let y = fast::rms_norm(x.as_dtype(Dtype::Float32)?, None, 1e-24)?;
        let y = &y * &self.gamma;
        Ok(y.as_dtype(dt)?)
    }
}

/// Cross-attention keys and values for one block, `[B, H, L, D]` each.
pub struct CrossKv {
    k: Array,
    v: Array,
}

struct Block {
    modulation: Option<Array>,
    ada_ln: Option<Linear>,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
    to_qkv: Linear,
    self_q_norm: Option<HeadRmsNorm>,
    self_k_norm: Option<HeadRmsNorm>,
    self_out: Linear,
    to_q: Linear,
    to_kv: Linear,
    cross_q_norm: Option<HeadRmsNorm>,
    cross_k_norm: Option<HeadRmsNorm>,
    cross_out: Linear,
    proj: Option<Linear>,
    mlp_in: Linear,
    mlp_out: Linear,
}

impl Block {
    fn load(w: &Weights, cfg: &FlowConfig, dt: Dtype) -> Result<Self> {
        let sa = w.sub("self_attn");
        let ca = w.sub("cross_attn");
        let (ca, proj) = match cfg.image_attn_mode.as_deref() {
            None | Some("cross") => (ca, None),
            Some("proj") => (ca.sub("cross_attn_block"), Some(Linear::load(&ca.sub("proj_linear"), dt)?)),
            Some(other) => anyhow::bail!("unknown image_attn_mode {other:?}"),
        };
        let (sqn, skn) = if cfg.qk_rms_norm {
            (Some(HeadRmsNorm::load(&sa.sub("q_rms_norm"))?), Some(HeadRmsNorm::load(&sa.sub("k_rms_norm"))?))
        } else {
            (None, None)
        };
        let (cqn, ckn) = if cfg.qk_rms_norm_cross {
            (Some(HeadRmsNorm::load(&ca.sub("q_rms_norm"))?), Some(HeadRmsNorm::load(&ca.sub("k_rms_norm"))?))
        } else {
            (None, None)
        };
        Ok(Self {
            modulation: if cfg.share_mod { Some(w.get_as("modulation", Dtype::Float32)?) } else { None },
            ada_ln: if cfg.share_mod { None } else { Some(Linear::load(&w.sub("adaLN_modulation.1"), dt)?) },
            norm1: LayerNorm::plain(1e-6),
            norm2: LayerNorm::load(&w.sub("norm2"), 1e-6)?,
            norm3: LayerNorm::plain(1e-6),
            to_qkv: Linear::load(&sa.sub("to_qkv"), dt)?,
            self_q_norm: sqn,
            self_k_norm: skn,
            self_out: Linear::load(&sa.sub("to_out"), dt)?,
            to_q: Linear::load(&ca.sub("to_q"), dt)?,
            to_kv: Linear::load(&ca.sub("to_kv"), dt)?,
            cross_q_norm: cqn,
            cross_k_norm: ckn,
            cross_out: Linear::load(&ca.sub("to_out"), dt)?,
            proj,
            mlp_in: Linear::load(&w.sub("mlp.mlp.0"), dt)?,
            mlp_out: Linear::load(&w.sub("mlp.mlp.2"), dt)?,
        })
    }

    fn cross_kv(&self, ctx: &Array, heads: i32) -> Result<CrossKv> {
        let (b, l) = (ctx.dim(0), ctx.dim(1));
        let kv = self.to_kv.forward(ctx)?.reshape(&[b, l, 2, heads, -1])?;
        let parts = kv.split_equal(2, 2)?;
        let mut k = parts[0].squeeze_axes(&[2])?;
        let v = parts[1].squeeze_axes(&[2])?;
        if let Some(n) = &self.cross_k_norm {
            k = n.forward(&k)?;
        }
        Ok(CrossKv { k: k.transpose_axes(&[0, 2, 1, 3])?, v: v.transpose_axes(&[0, 2, 1, 3])? })
    }

    fn forward(&self, x: &Array, mod_: &Array, kv: &CrossKv, proj: Option<&Array>, rope: Option<&Rope3d>, heads: i32) -> Result<Array> {
        let dt = x.dtype();
        let (b, n, c) = (x.dim(0), x.dim(1), x.dim(2));
        let m = match (&self.modulation, &self.ada_ln) {
            (Some(p), _) => (p + mod_).as_dtype(dt)?,
            (None, Some(l)) => l.forward(&silu(mod_)?)?,
            _ => unreachable!(),
        };
        let chunks = m.reshape(&[b, 6, 1, c])?.split_equal(6, 1)?;
        let chunk = |i: usize| chunks[i].squeeze_axes(&[1]);
        let (shift_msa, scale_msa, gate_msa) = (chunk(0)?, chunk(1)?, chunk(2)?);
        let (shift_mlp, scale_mlp, gate_mlp) = (chunk(3)?, chunk(4)?, chunk(5)?);
        let one = scalar(1.0, dt);
        let scale = 1.0 / (c as f32 / heads as f32).sqrt();

        let fused = kernels::enabled();
        let t = |a: &Array| a.transpose_axes(&[0, 2, 1, 3]);

        // Self-attention.
        let h = if fused {
            kernels::layernorm_modulate(x, &scale_msa, &shift_msa)?
        } else {
            let h = self.norm1.forward(x)?;
            &h * &(&one + &scale_msa) + &shift_msa
        };
        let qkv = self.to_qkv.forward(&h)?;
        let o = match (&self.self_q_norm, &self.self_k_norm, rope) {
            (Some(nq), Some(nk), Some(r)) if fused && c / heads == 128 => {
                let (q, k, v) = kernels::qkv_norm_rope(&qkv, heads, &nq.gamma, &nk.gamma, &r.cos, &r.sin)?;
                fast::scaled_dot_product_attention(q, k, v, scale, None, None)?
            }
            _ => {
                let qkv = qkv.reshape(&[b, n, 3, heads, -1])?;
                let parts = qkv.split_equal(3, 2)?;
                let mut q = parts[0].squeeze_axes(&[2])?;
                let mut k = parts[1].squeeze_axes(&[2])?;
                let v = parts[2].squeeze_axes(&[2])?;
                if let Some(nq) = &self.self_q_norm {
                    q = nq.forward(&q)?;
                }
                if let Some(nk) = &self.self_k_norm {
                    k = nk.forward(&k)?;
                }
                if let Some(r) = rope {
                    q = r.apply(&q)?;
                    k = r.apply(&k)?;
                }
                fast::scaled_dot_product_attention(t(&q)?, t(&k)?, t(&v)?, scale, None, None)?
            }
        };
        let o = o.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, n, c])?;
        let h = self.self_out.forward(&o)?;
        let x = x + &(&h * &gate_msa);

        // Cross-attention to the image tokens.
        let h = self.norm2.forward(&x)?;
        let mut q = self.to_q.forward(&h)?.reshape(&[b, n, heads, -1])?;
        if let Some(nq) = &self.cross_q_norm {
            q = nq.forward(&q)?;
        }
        let o = fast::scaled_dot_product_attention(t(&q)?, &kv.k, &kv.v, scale, None, None)?;
        let o = o.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, n, c])?;
        let mut x = &x + &self.cross_out.forward(&o)?;
        if let (Some(l), Some(p)) = (&self.proj, proj) {
            x = &x + &l.forward(p)?;
        }

        // Feed-forward.
        let h = if fused {
            kernels::layernorm_modulate(&x, &scale_mlp, &shift_mlp)?
        } else {
            let h = self.norm3.forward(&x)?;
            &h * &(&one + &scale_mlp) + &shift_mlp
        };
        let h = self.mlp_in.forward(&h)?;
        let h = if fused { kernels::gelu_tanh(&h)? } else { gelu_tanh(&h)? };
        let h = self.mlp_out.forward(&h)?;
        Ok(&x + &(&h * &gate_mlp))
    }
}

pub struct FlowDit {
    pub cfg: FlowConfig,
    dtype: Dtype,
    t_fc1: Linear,
    t_fc2: Linear,
    shared_ada: Option<Linear>,
    input_layer: Linear,
    blocks: Vec<Block>,
    out_layer: Linear,
}

impl FlowDit {
    pub fn load(cfg: FlowConfig, w: &Weights) -> Result<Self> {
        let dt = cfg.torso_dtype();
        let f32_ = Dtype::Float32;
        let blocks = (0..cfg.num_blocks).map(|i| Block::load(&w.sub(format!("blocks.{i}")), &cfg, dt)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dtype: dt,
            t_fc1: Linear::load(&w.sub("t_embedder.mlp.0"), f32_)?,
            t_fc2: Linear::load(&w.sub("t_embedder.mlp.2"), f32_)?,
            shared_ada: if cfg.share_mod { Some(Linear::load(&w.sub("adaLN_modulation.1"), f32_)?) } else { None },
            input_layer: Linear::load(&w.sub("input_layer"), f32_)?,
            blocks,
            out_layer: Linear::load(&w.sub("out_layer"), f32_)?,
            cfg,
        })
    }

    pub fn from_files(config: &Path, weights: &Path) -> Result<Self> {
        let cfg = FlowConfig::from_file(config)?;
        let w = Weights::load(weights)?;
        Self::load(cfg, &w)
    }

    /// The model's RoPE table for the given voxel coordinates.
    pub fn rope(&self, coords: &[[i32; 3]]) -> Option<Rope3d> {
        match self.cfg.pe_mode.as_deref() {
            Some("rope") => Some(Rope3d::new(coords, self.cfg.head_dim() as usize, (1.0, 10000.0))),
            _ => None,
        }
    }

    /// Precomputes the cross-attention keys and values of every block for `cond` `[B, L, C]`.
    pub fn prepare_context(&self, cond: &Array) -> Result<Vec<CrossKv>> {
        let ctx = cond.as_dtype(self.dtype)?;
        self.blocks.iter().map(|b| b.cross_kv(&ctx, self.cfg.heads())).collect()
    }

    /// One velocity prediction. `x`: `[B, N, in_channels]` float32, `t`: one timestep
    /// (already multiplied by 1000) per batch row. Returns `[B, N, out_channels]` float32.
    pub fn forward(&self, x: &Array, t: &[f32], ctx: &[CrossKv], rope: Option<&Rope3d>) -> Result<Array> {
        self.forward_projected(x, t, ctx, None, rope)
    }

    /// [`Self::forward`] for a model with `image_attn_mode: proj`. `proj`: `[B, N, proj_in_channels]`.
    pub fn forward_projected(&self, x: &Array, t: &[f32], ctx: &[CrossKv], proj: Option<&Array>, rope: Option<&Rope3d>) -> Result<Array> {
        anyhow::ensure!(proj.is_some() == self.blocks[0].proj.is_some(), "projected features do not match the model");
        let proj = proj.map(|p| p.as_dtype(self.dtype)).transpose()?;
        let mut h = self.input_layer.forward(&x.as_dtype(Dtype::Float32)?)?.as_dtype(self.dtype)?;
        let temb = timestep_embedding(t, 256);
        let mut temb = self.t_fc2.forward(&silu(&self.t_fc1.forward(&temb)?)?)?;
        if let Some(ada) = &self.shared_ada {
            temb = ada.forward(&silu(&temb)?)?;
        }
        let temb = temb.as_dtype(self.dtype)?;
        let heads = self.cfg.heads();
        for (block, kv) in self.blocks.iter().zip(ctx) {
            h = block.forward(&h, &temb, kv, proj.as_ref(), rope, heads)?;
        }
        let h = fast::layer_norm(h.as_dtype(Dtype::Float32)?, None, None, 1e-5)?;
        self.out_layer.forward(&h)
    }
}
