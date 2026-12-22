//! BiRefNet background removal, TRELLIS.2's `rembg_model`
//! (`trellis2/pipelines/rembg/BiRefNet.py` + the `ZhengPeng7/BiRefNet` remote code).
//!
//! Swin backbone run at full and half resolution (`mul_scl_ipt = 'cat'`), three
//! context skips into the squeeze block, BiRefNet decoder with deformable ASPP,
//! input patch blocks and gradient attention. Inference in float32 like the
//! original; layer sizes are read from the checkpoint, so RMBG-2.0 loads too.

use std::path::Path;

use anyhow::ensure;
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array, Dtype};

use crate::hub;
use crate::imageops::{resize, Filter, Image8};
use crate::nn::{LayerNorm, Linear};
use crate::weights::Weights;
use crate::Result;

/// Network input size (`transforms.Resize((1024, 1024))`).
pub const SIZE: usize = 1024;
const F32: Dtype = Dtype::Float32;
const BN_EPS: f32 = 1e-5;

thread_local! {
    // torchvision `deformable_im2col` for one image: bilinear samples at the offset
    // kernel taps times the modulation mask. x: [H, W, C], off: [P, 2K] (dy, dx per
    // tap), msk: [P, K] for output positions p0 .. p0 + P. cols: [P, K, C].
    static DEFORM_IM2COL: MetalKernel = MetalKernel::new(
        "birefnet_deform_im2col",
        &["x", "off", "msk", "p0"],
        &["cols"],
        r#"
            uint gid = thread_position_in_grid.x;
            uint c = gid % C;
            uint k = (gid / C) % K;
            uint pl = gid / (C * K);
            int p = int(pl) + p0[0];
            int oy = p / W;
            int ox = p % W;
            int i = int(k) / KW;
            int j = int(k) % KW;
            float y = float(oy - PAD + i) + off[pl * (2 * K) + 2 * k];
            float xx = float(ox - PAD + j) + off[pl * (2 * K) + 2 * k + 1];
            float val = 0.0f;
            if (!(y <= -1.0f || float(H) <= y || xx <= -1.0f || float(W) <= xx)) {
                int yl = int(metal::floor(y));
                int xl = int(metal::floor(xx));
                int yh = yl + 1;
                int xh = xl + 1;
                float lh = y - float(yl);
                float lw = xx - float(xl);
                float hh = 1.0f - lh;
                float hw = 1.0f - lw;
                float v1 = (yl >= 0 && xl >= 0) ? x[(yl * W + xl) * C + c] : 0.0f;
                float v2 = (yl >= 0 && xh <= W - 1) ? x[(yl * W + xh) * C + c] : 0.0f;
                float v3 = (yh <= H - 1 && xl >= 0) ? x[(yh * W + xl) * C + c] : 0.0f;
                float v4 = (yh <= H - 1 && xh <= W - 1) ? x[(yh * W + xh) * C + c] : 0.0f;
                val = hh * hw * v1 + hh * lw * v2 + lh * hw * v3 + lh * lw * v4;
            }
            cols[gid] = msk[pl * K + k] * val;
        "#,
        MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() },
    ).expect("deform im2col kernel");

    // `F.interpolate(mode='bilinear', align_corners=True)` on [H, W, C] with
    // PyTorch's precomputed (index, lambda) pairs per output row and column.
    static BILINEAR: MetalKernel = MetalKernel::new(
        "birefnet_bilinear_ac",
        &["x", "hi", "hl", "wi", "wl"],
        &["out"],
        r#"
            uint gid = thread_position_in_grid.x;
            uint c = gid % C;
            uint ox = (gid / C) % OW;
            uint oy = gid / (C * OW);
            int h0 = hi[2 * oy];
            int h1 = hi[2 * oy + 1];
            int w0 = wi[2 * ox];
            int w1 = wi[2 * ox + 1];
            float b0 = wl[2 * ox];
            float b1 = wl[2 * ox + 1];
            float t0 = x[(h0 * W + w0) * C + c] * b0 + x[(h0 * W + w1) * C + c] * b1;
            float t1 = x[(h1 * W + w0) * C + c] * b0 + x[(h1 * W + w1) * C + c] * b1;
            out[gid] = t0 * hl[2 * oy] + t1 * hl[2 * oy + 1];
        "#,
        MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() },
    ).expect("bilinear kernel");
}

fn int_arg(name: &str, v: i32) -> (String, TemplateArg) {
    (name.to_string(), TemplateArg::Int(v))
}

/// PyTorch `compute_indices_weights_linear` with `align_corners=True`.
fn linear_taps(in_size: i32, out_size: i32) -> (Vec<i32>, Vec<f32>) {
    let scale = if out_size > 1 { (in_size - 1) as f32 / (out_size - 1) as f32 } else { 0.0 };
    let mut idx = Vec::with_capacity(out_size as usize * 2);
    let mut lam = Vec::with_capacity(out_size as usize * 2);
    for i in 0..out_size {
        let src = scale * i as f32;
        let i0 = (src.floor() as i32).min(in_size - 1);
        let l1 = (src - i0 as f32).clamp(0.0, 1.0);
        idx.extend([i0, i0 + if i0 < in_size - 1 { 1 } else { 0 }]);
        lam.extend([1.0 - l1, l1]);
    }
    (idx, lam)
}

/// Bilinear resize with `align_corners=True` of `x: [1, H, W, C]` (float32).
fn interpolate(x: &Array, oh: i32, ow: i32) -> Result<Array> {
    let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3));
    if (h, w) == (oh, ow) {
        return Ok(x.clone());
    }
    if (h, w) == (1, 1) {
        return Ok(ops::broadcast_to(x, &[1, oh, ow, c])?);
    }
    let (hi, hl) = linear_taps(h, oh);
    let (wi, wl) = linear_taps(w, ow);
    let n = oh * ow * c;
    let out = BILINEAR.with(|k| unsafe {
        k.apply(
            &[
                x,
                &Array::from_slice(&hi, &[oh, 2]),
                &Array::from_slice(&hl, &[oh, 2]),
                &Array::from_slice(&wi, &[ow, 2]),
                &Array::from_slice(&wl, &[ow, 2]),
            ],
            &[MetalKernelOutput { shape: vec![1, oh, ow, c], dtype: F32 }],
            (n, 1, 1),
            (256, 1, 1),
            MetalKernelApplyOptions { template_args: vec![int_arg("C", c), int_arg("W", w), int_arg("OW", ow)], ..Default::default() },
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

/// `torch.sigmoid` as ATen computes it, `1 / (1 + exp(-x))`. MLX's `1 - 1 / (1 + exp(x))`
/// for positive inputs rounds saturated values differently (255 vs 254 in the mask).
fn sigmoid(x: &Array) -> Result<Array> {
    Ok(ops::reciprocal(&(&ops::exp(&x.negative()?)? + 1.0f32))?)
}

fn relu(x: &Array) -> Result<Array> {
    Ok(ops::maximum(x, Array::from_f32(0.0))?)
}

fn cat(xs: &[&Array]) -> Result<Array> {
    Ok(ops::concatenate(xs, -1)?)
}

/// `nn.Conv2d` on NHWC input.
struct Conv {
    w: Array,
    b: Option<Array>,
    stride: i32,
    pad: i32,
}

impl Conv {
    /// Stride 1 with "same" padding (`k // 2`), as every decoder conv.
    fn load(w: &Weights) -> Result<Self> {
        let weight = w.get_as("weight", F32)?;
        let pad = weight.dim(2) / 2;
        Self::load_with(w, 1, pad)
    }

    fn load_with(w: &Weights, stride: i32, pad: i32) -> Result<Self> {
        let weight = w.get_as("weight", F32)?.transpose_axes(&[0, 2, 3, 1])?;
        weight.eval()?;
        Ok(Self { w: weight, b: w.opt_as("bias", F32)?, stride, pad })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let y = ops::conv2d(x, &self.w, (self.stride, self.stride), (self.pad, self.pad), None, None)?;
        Ok(match &self.b {
            Some(b) => &y + b,
            None => y,
        })
    }
}

/// Eval-mode `nn.BatchNorm2d` as ATen computes it: `x * alpha + beta`.
struct BatchNorm {
    alpha: Array,
    beta: Array,
}

impl BatchNorm {
    fn load(w: &Weights) -> Result<Self> {
        let get = |k: &str| -> Result<Vec<f32>> {
            let a = w.get_as(k, F32)?;
            a.eval()?;
            Ok(a.as_slice::<f32>().to_vec())
        };
        let (mean, var) = (get("running_mean")?, get("running_var")?);
        let (weight, bias) = (get("weight")?, get("bias")?);
        let alpha: Vec<f32> = var.iter().zip(&weight).map(|(v, g)| (1.0 / (v + BN_EPS).sqrt()) * g).collect();
        let beta: Vec<f32> = bias.iter().zip(&mean).zip(&alpha).map(|((b, m), a)| b - m * a).collect();
        let n = alpha.len() as i32;
        Ok(Self { alpha: Array::from_slice(&alpha, &[n]), beta: Array::from_slice(&beta, &[n]) })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(&(x * &self.alpha) + &self.beta)
    }
}

/// `DeformableConv2d` (torchvision `deform_conv2d` with a modulation mask).
struct DeformConv {
    offset: Conv,
    modulator: Conv,
    /// `[K * C, O]`, rows ordered (tap, channel).
    weight: Array,
    k: i32,
    pad: i32,
}

/// Upper bound on the im2col buffer (floats) per chunk of output positions.
const COLS_CHUNK: i64 = 1 << 26;

impl DeformConv {
    fn load(w: &Weights) -> Result<Self> {
        let rw = w.get_as("regular_conv.weight", F32)?;
        let (o, c, k) = (rw.dim(0), rw.dim(1), rw.dim(2));
        let weight = rw.transpose_axes(&[2, 3, 1, 0])?.reshape(&[k * k * c, o])?;
        weight.eval()?;
        Ok(Self { offset: Conv::load(&w.sub("offset_conv"))?, modulator: Conv::load(&w.sub("modulator_conv"))?, weight, k, pad: k / 2 })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3));
        let kk = self.k * self.k;
        let p = h * w;
        let off = self.offset.forward(x)?.reshape(&[p, 2 * kk])?;
        let msk = (&sigmoid(&self.modulator.forward(x)?)? * 2.0f32).reshape(&[p, kk])?;
        let chunk = ((COLS_CHUNK / (kk * c) as i64).max(1) as i32).min(p);
        let mut outs = Vec::new();
        let mut p0 = 0;
        while p0 < p {
            let n = chunk.min(p - p0);
            let cols = DEFORM_IM2COL.with(|kern| unsafe {
                kern.apply(
                    &[x, &off.index((p0..p0 + n, ..)), &msk.index((p0..p0 + n, ..)), &Array::from_slice(&[p0], &[1])],
                    &[MetalKernelOutput { shape: vec![n, kk * c], dtype: F32 }],
                    (n * kk * c, 1, 1),
                    (256, 1, 1),
                    MetalKernelApplyOptions {
                        template_args: vec![
                            int_arg("C", c),
                            int_arg("K", kk),
                            int_arg("KW", self.k),
                            int_arg("PAD", self.pad),
                            int_arg("H", h),
                            int_arg("W", w),
                        ],
                        ..Default::default()
                    },
                )
            })?;
            let y = cols.into_iter().next().unwrap().matmul(&self.weight)?;
            if n < p {
                y.eval()?;
            }
            outs.push(y);
            p0 += n;
        }
        let y = if outs.len() == 1 { outs.pop().unwrap() } else { ops::concatenate(&outs.iter().collect::<Vec<_>>(), 0)? };
        Ok(y.reshape(&[1, h, w, -1])?)
    }
}

/// `ASPPDeformable` (eval: BatchNorm with running stats, dropout off).
struct Aspp {
    branches: Vec<(DeformConv, BatchNorm)>,
    gap_conv: Conv,
    gap_bn: BatchNorm,
    conv1: Conv,
    bn1: BatchNorm,
}

impl Aspp {
    fn load(w: &Weights) -> Result<Self> {
        let branch = |b: Weights| -> Result<_> { Ok((DeformConv::load(&b.sub("atrous_conv"))?, BatchNorm::load(&b.sub("bn"))?)) };
        let mut branches = vec![branch(w.sub("aspp1"))?];
        let mut i = 0;
        while w.contains(&format!("aspp_deforms.{i}.atrous_conv.regular_conv.weight")) {
            branches.push(branch(w.sub(format!("aspp_deforms.{i}")))?);
            i += 1;
        }
        Ok(Self {
            branches,
            gap_conv: Conv::load(&w.sub("global_avg_pool.1"))?,
            gap_bn: BatchNorm::load(&w.sub("global_avg_pool.2"))?,
            conv1: Conv::load(&w.sub("conv1"))?,
            bn1: BatchNorm::load(&w.sub("bn1"))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let (h, w) = (x.dim(1), x.dim(2));
        let mut ys = self.branches.iter().map(|(conv, bn)| relu(&bn.forward(&conv.forward(x)?)?)).collect::<Result<Vec<_>>>()?;
        let g = x.mean_axes(&[1, 2], true)?;
        let g = relu(&self.gap_bn.forward(&self.gap_conv.forward(&g)?)?)?;
        ys.push(interpolate(&g, h, w)?);
        let y = cat(&ys.iter().collect::<Vec<_>>())?;
        relu(&self.bn1.forward(&self.conv1.forward(&y)?)?)
    }
}

/// `BasicDecBlk` with `dec_att = 'ASPPDeformable'`.
struct DecBlk {
    conv_in: Conv,
    bn_in: BatchNorm,
    att: Aspp,
    conv_out: Conv,
    bn_out: BatchNorm,
}

impl DecBlk {
    fn load(w: &Weights) -> Result<Self> {
        Ok(Self {
            conv_in: Conv::load(&w.sub("conv_in"))?,
            bn_in: BatchNorm::load(&w.sub("bn_in"))?,
            att: Aspp::load(&w.sub("dec_att"))?,
            conv_out: Conv::load(&w.sub("conv_out"))?,
            bn_out: BatchNorm::load(&w.sub("bn_out"))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let x = relu(&self.bn_in.forward(&self.conv_in.forward(x)?)?)?;
        let x = self.att.forward(&x)?;
        self.bn_out.forward(&self.conv_out.forward(&x)?)
    }
}

/// `SimpleConvs`: two 3x3 convs without activation.
struct SimpleConvs {
    conv1: Conv,
    conv_out: Conv,
}

impl SimpleConvs {
    fn load(w: &Weights) -> Result<Self> {
        Ok(Self { conv1: Conv::load(&w.sub("conv1"))?, conv_out: Conv::load(&w.sub("conv_out"))? })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        self.conv_out.forward(&self.conv1.forward(x)?)
    }
}

/// Gradient attention (`gdt_convs_*` -> `gdt_convs_attn_*`, eval path).
struct GdtAttn {
    conv: Conv,
    bn: BatchNorm,
    attn: Conv,
}

impl GdtAttn {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        Ok(Self {
            conv: Conv::load(&w.sub(format!("gdt_convs_{i}.0")))?,
            bn: BatchNorm::load(&w.sub(format!("gdt_convs_{i}.1")))?,
            attn: Conv::load(&w.sub(format!("gdt_convs_attn_{i}.0")))?,
        })
    }

    /// `p * sigmoid(attn(relu(bn(conv(p)))))`.
    fn forward(&self, p: &Array) -> Result<Array> {
        let g = relu(&self.bn.forward(&self.conv.forward(p)?)?)?;
        Ok(p * &sigmoid(&self.attn.forward(&g)?)?)
    }
}

/// `image2patches(x, patch_ref, 'b c (hg h) (wg w) -> b (c hg wg) h w')` in NHWC.
fn image_patches(x: &Array, h: i32, w: i32) -> Result<Array> {
    let (hh, ww, c) = (x.dim(1), x.dim(2), x.dim(3));
    let (gh, gw) = (hh / h, ww / w);
    Ok(x.reshape(&[gh, h, gw, w, c])?.transpose_axes(&[1, 3, 4, 0, 2])?.reshape(&[1, h, w, c * gh * gw])?)
}

struct Decoder {
    ipt: Vec<SimpleConvs>,
    blocks: Vec<DecBlk>,
    gdt: Vec<GdtAttn>,
    lateral: Vec<Conv>,
    conv_out1: Conv,
}

impl Decoder {
    fn load(w: &Weights) -> Result<Self> {
        Ok(Self {
            // ipt_blk5 .. ipt_blk1, decoder_block4 .. 1, gdt 4 .. 2, lateral_block4 .. 2.
            ipt: (1..=5).rev().map(|i| SimpleConvs::load(&w.sub(format!("ipt_blk{i}")))).collect::<Result<_>>()?,
            blocks: (1..=4).rev().map(|i| DecBlk::load(&w.sub(format!("decoder_block{i}")))).collect::<Result<_>>()?,
            gdt: (2..=4).rev().map(|i| GdtAttn::load(w, i)).collect::<Result<_>>()?,
            lateral: (2..=4).rev().map(|i| Conv::load(&w.sub(format!("lateral_block{i}.conv")))).collect::<Result<_>>()?,
            conv_out1: Conv::load(&w.sub("conv_out1.0"))?,
        })
    }

    /// `x`: normalised input, `feats`: x1 .. x4 (x4 after the squeeze block).
    /// Returns the final logits `[1, H, W, 1]`.
    fn forward(&self, x: &Array, feats: &[Array; 4]) -> Result<Array> {
        let with_patches = |p: &Array, blk: &SimpleConvs| -> Result<Array> {
            let (h, w) = (p.dim(1), p.dim(2));
            let patches = interpolate(&image_patches(x, h, w)?, h, w)?;
            cat(&[p, &blk.forward(&patches)?])
        };
        let mut p = with_patches(&feats[3], &self.ipt[0])?;
        for s in 0..3 {
            let skip = &feats[2 - s];
            let ps = self.gdt[s].forward(&self.blocks[s].forward(&p)?)?;
            let up = interpolate(&ps, skip.dim(1), skip.dim(2))?;
            let q = &up + &self.lateral[s].forward(skip)?;
            p = with_patches(&q, &self.ipt[s + 1])?;
            p.eval()?;
        }
        let p = self.blocks[3].forward(&p)?;
        let p = interpolate(&p, x.dim(1), x.dim(2))?;
        let p = with_patches(&p, &self.ipt[4])?;
        self.conv_out1.forward(&p)
    }
}

struct SwinBlock {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    /// Relative position bias `[heads, N, N]`.
    bias: Array,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    heads: i32,
    shift: i32,
}

/// `torch.roll` by `s` along the first two axes of `[H, W, C]`.
fn roll2(x: &Array, s: i32) -> Result<Array> {
    let (h, w) = (x.dim(0), x.dim(1));
    let (sh, sw) = (s.rem_euclid(h), s.rem_euclid(w));
    let x = ops::concatenate(&[&x.index((h - sh.., .., ..)), &x.index((..h - sh, .., ..))], 0)?;
    Ok(ops::concatenate(&[&x.index((.., w - sw.., ..)), &x.index((.., ..w - sw, ..))], 1)?)
}

impl SwinBlock {
    fn load(w: &Weights, ws: i32, shift: i32) -> Result<Self> {
        let a = w.sub("attn");
        let table = a.get_as("relative_position_bias_table", F32)?;
        let heads = table.dim(1);
        let n = ws * ws;
        let mut idx = Vec::with_capacity((n * n) as usize);
        for i in 0..n {
            for j in 0..n {
                let dh = i / ws - j / ws + ws - 1;
                let dw = i % ws - j % ws + ws - 1;
                idx.push(dh * (2 * ws - 1) + dw);
            }
        }
        let bias = table.take_axis(Array::from_slice(&idx, &[n * n]), 0)?.reshape(&[n, n, heads])?.transpose_axes(&[2, 0, 1])?;
        bias.eval()?;
        Ok(Self {
            norm1: LayerNorm::load(&w.sub("norm1"), 1e-5)?,
            qkv: Linear::load(&a.sub("qkv"), F32)?,
            proj: Linear::load(&a.sub("proj"), F32)?,
            bias,
            norm2: LayerNorm::load(&w.sub("norm2"), 1e-5)?,
            fc1: Linear::load(&w.sub("mlp.fc1"), F32)?,
            fc2: Linear::load(&w.sub("mlp.fc2"), F32)?,
            heads,
            shift,
        })
    }

    /// `x`: `[H*W, C]`; `mask`: `[nW, 1, N, N]` for shifted blocks.
    fn forward(&self, x: &Array, h: i32, w: i32, ws: i32, mask: &Array) -> Result<Array> {
        let c = x.dim(1);
        let (hp, wp) = ((h + ws - 1) / ws * ws, (w + ws - 1) / ws * ws);
        let mut y = self.norm1.forward(x)?.reshape(&[h, w, c])?;
        if (hp, wp) != (h, w) {
            y = ops::pad(&y, &[(0, hp - h), (0, wp - w), (0, 0)], None, None)?;
        }
        if self.shift > 0 {
            y = roll2(&y, -self.shift)?;
        }
        let (nh, nw) = (hp / ws, wp / ws);
        let (n, d) = (ws * ws, c / self.heads);
        let win = y.reshape(&[nh, ws, nw, ws, c])?.transpose_axes(&[0, 2, 1, 3, 4])?.reshape(&[nh * nw * n, c])?;
        let qkv = self.qkv.forward(&win)?.reshape(&[nh * nw, n, 3, self.heads, d])?.transpose_axes(&[2, 0, 3, 1, 4])?;
        let q = &qkv.index(0) * ((d as f64).powf(-0.5) as f32);
        let attn = &q.matmul(&qkv.index(1).transpose_axes(&[0, 1, 3, 2])?)? + &self.bias;
        let attn = if self.shift > 0 { &attn + mask } else { attn };
        let attn = ops::softmax_axis(&attn, -1, true)?;
        let o = attn.matmul(qkv.index(2))?.transpose_axes(&[0, 2, 1, 3])?.reshape(&[nh * nw * n, c])?;
        let o = self.proj.forward(&o)?;
        let mut y = o.reshape(&[nh, nw, ws, ws, c])?.transpose_axes(&[0, 2, 1, 3, 4])?.reshape(&[hp, wp, c])?;
        if self.shift > 0 {
            y = roll2(&y, self.shift)?;
        }
        if (hp, wp) != (h, w) {
            y = y.index((..h, ..w, ..));
        }
        let x = x + &y.reshape(&[h * w, c])?;
        let m = self.fc2.forward(&mlx_rs::nn::gelu(&self.fc1.forward(&self.norm2.forward(&x)?)?)?)?;
        Ok(&x + &m)
    }
}

/// `BasicLayer.forward`'s SW-MSA mask: `[nW, 1, N, N]` with 0 / -100.
fn shift_mask(hp: i32, wp: i32, ws: i32, shift: i32) -> Array {
    let region = |v: i32, size: i32| -> i32 {
        if v < size - ws {
            0
        } else if v < size - shift {
            1
        } else {
            2
        }
    };
    let (nh, nw, n) = (hp / ws, wp / ws, ws * ws);
    let mut ids = Vec::with_capacity((nh * nw * n) as usize);
    for a in 0..nh {
        for b in 0..nw {
            for i in 0..ws {
                for j in 0..ws {
                    ids.push(region(a * ws + i, hp) * 3 + region(b * ws + j, wp));
                }
            }
        }
    }
    let mut mask = Vec::with_capacity((nh * nw * n * n) as usize);
    for win in ids.chunks_exact(n as usize) {
        for a in win {
            for b in win {
                mask.push(if b - a != 0 { -100.0f32 } else { 0.0 });
            }
        }
    }
    Array::from_slice(&mask, &[nh * nw, 1, n, n])
}

struct SwinStage {
    blocks: Vec<SwinBlock>,
    /// PatchMerging (`norm`, `reduction`) to the next stage.
    down: Option<(LayerNorm, Linear)>,
    norm_out: LayerNorm,
}

struct Swin {
    patch: Conv,
    patch_norm: LayerNorm,
    stages: Vec<SwinStage>,
    ws: i32,
}

impl Swin {
    fn load(w: &Weights) -> Result<Self> {
        let table = w.get("layers.0.blocks.0.attn.relative_position_bias_table")?;
        let ws = ((table.dim(0) as f64).sqrt() as i32 + 1) / 2;
        let p = w.get("patch_embed.proj.weight")?.dim(2);
        let mut stages = Vec::new();
        let mut i = 0;
        while w.contains(&format!("layers.{i}.blocks.0.norm1.weight")) {
            let l = w.sub(format!("layers.{i}"));
            let mut blocks = Vec::new();
            let mut j = 0;
            while l.contains(&format!("blocks.{j}.norm1.weight")) {
                blocks.push(SwinBlock::load(&l.sub(format!("blocks.{j}")), ws, if j % 2 == 0 { 0 } else { ws / 2 })?);
                j += 1;
            }
            let down = if l.contains("downsample.reduction.weight") {
                Some((LayerNorm::load(&l.sub("downsample.norm"), 1e-5)?, Linear::load(&l.sub("downsample.reduction"), F32)?))
            } else {
                None
            };
            stages.push(SwinStage { blocks, down, norm_out: LayerNorm::load(&w.sub(format!("norm{i}")), 1e-5)? });
            i += 1;
        }
        ensure!(stages.len() == 4, "expected a 4-stage Swin backbone, found {}", stages.len());
        Ok(Self {
            patch: Conv::load_with(&w.sub("patch_embed.proj"), p, 0)?,
            patch_norm: LayerNorm::load(&w.sub("patch_embed.norm"), 1e-5)?,
            stages,
            ws,
        })
    }

    /// `x`: `[1, H, W, 3]`. Returns the four normalised stage outputs (NHWC).
    fn forward(&self, x: &Array) -> Result<[Array; 4]> {
        let y = self.patch.forward(x)?;
        let (mut h, mut w, c) = (y.dim(1), y.dim(2), y.dim(3));
        let mut t = self.patch_norm.forward(&y.reshape(&[h * w, c])?)?;
        let mut outs = Vec::with_capacity(4);
        for s in &self.stages {
            let ws = self.ws;
            let (hp, wp) = ((h + ws - 1) / ws * ws, (w + ws - 1) / ws * ws);
            let mask = shift_mask(hp, wp, ws, ws / 2);
            for b in &s.blocks {
                t = b.forward(&t, h, w, ws, &mask)?;
            }
            let c = t.dim(1);
            let out = s.norm_out.forward(&t)?.reshape(&[1, h, w, c])?;
            out.eval()?;
            outs.push(out);
            if let Some((norm, red)) = &s.down {
                let m = t.reshape(&[h / 2, 2, w / 2, 2, c])?.transpose_axes(&[0, 2, 3, 1, 4])?.reshape(&[h / 2 * (w / 2), 4 * c])?;
                t = red.forward(&norm.forward(&m)?)?;
                h /= 2;
                w /= 2;
            }
        }
        outs.try_into().map_err(|_| anyhow::anyhow!("swin stages"))
    }
}

pub struct BiRefNet {
    bb: Swin,
    squeeze: Vec<DecBlk>,
    decoder: Decoder,
}

impl BiRefNet {
    pub fn from_file(path: &Path) -> Result<Self> {
        let w = Weights::load(path)?;
        let mut squeeze = Vec::new();
        while w.contains(&format!("squeeze_module.{}.conv_in.weight", squeeze.len())) {
            squeeze.push(DecBlk::load(&w.sub(format!("squeeze_module.{}", squeeze.len())))?);
        }
        Ok(Self { bb: Swin::load(&w.sub("bb"))?, squeeze, decoder: Decoder::load(&w.sub("decoder"))? })
    }

    /// Loads `model.safetensors` of `repo` (for example `ZhengPeng7/BiRefNet` or
    /// `briaai/RMBG-2.0`) from the Hugging Face cache.
    pub fn from_repo(repo: &str) -> Result<Self> {
        Self::from_file(&hub::resolve(repo, "model.safetensors")?)
    }

    /// `model(x)[-1]`: logits `[1, H, W, 1]` for the normalised input `x: [1, H, W, 3]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let (h, w) = (x.dim(1), x.dim(2));
        let full = self.bb.forward(x)?;
        let half = self.bb.forward(&interpolate(x, h / 2, w / 2)?)?;
        let mut feats = Vec::with_capacity(4);
        for (a, b) in full.iter().zip(&half) {
            let f = cat(&[a, &interpolate(b, a.dim(1), a.dim(2))?])?;
            f.eval()?;
            feats.push(f);
        }
        let (h4, w4) = (feats[3].dim(1), feats[3].dim(2));
        let mut x4 =
            cat(&[&interpolate(&feats[0], h4, w4)?, &interpolate(&feats[1], h4, w4)?, &interpolate(&feats[2], h4, w4)?, &feats[3]])?;
        for blk in &self.squeeze {
            x4 = blk.forward(&x4)?;
        }
        feats[3] = x4;
        let feats: [Array; 4] = feats.try_into().map_err(|_| anyhow::anyhow!("features"))?;
        self.decoder.forward(x, &feats)
    }

    /// `ToTensor` + `Normalize(ImageNet)` of a `SIZE x SIZE` RGB image to `[1, S, S, 3]`.
    pub fn normalize(rgb: &Image8) -> Array {
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let data: Vec<f32> = rgb.data.iter().enumerate().map(|(i, &v)| (v as f32 / 255.0 - mean[i % 3]) / std[i % 3]).collect();
        Array::from_slice(&data, &[1, rgb.height as i32, rgb.width as i32, 3])
    }

    /// Sigmoid of the prediction for the 1024 input, `[1024 * 1024]` floats.
    pub fn predict_raw(&self, rgb1024: &Image8) -> Result<Vec<f32>> {
        let logits = self.forward(&Self::normalize(rgb1024))?;
        let p = sigmoid(&logits)?;
        p.eval()?;
        Ok(p.as_slice::<f32>().to_vec())
    }

    /// The `SIZE x SIZE` network input (`transforms.Resize((1024, 1024))` on the PIL image).
    pub fn input_image(rgb: &Image8) -> Image8 {
        resize(&rgb.to_rgb(), SIZE, SIZE, Filter::Bilinear)
    }

    /// The single-channel alpha mask at the size of `img` (`ToPILImage` + `resize`).
    pub fn predict_mask(&self, img: &Image8) -> Result<Image8> {
        let pred = self.predict_raw(&Self::input_image(img))?;
        let mask = Image8 { width: SIZE, height: SIZE, channels: 1, data: pred.iter().map(|&v| (v * 255.0) as u8).collect() };
        Ok(resize(&mask, img.width, img.height, Filter::Bicubic))
    }

    /// `BiRefNet.__call__`: the RGB image with the predicted mask as alpha.
    pub fn remove_background(&self, img: &Image8) -> Result<Image8> {
        let rgb = img.to_rgb();
        let mask = self.predict_mask(&rgb)?;
        let data = rgb.data.as_chunks::<3>().0.iter().zip(&mask.data).flat_map(|(p, &a)| [p[0], p[1], p[2], a]).collect();
        Ok(Image8 { width: rgb.width, height: rgb.height, channels: 4, data })
    }
}
