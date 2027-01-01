//! The TRELLIS.2 image-to-3D pipeline (`Trellis2ImageTo3DPipeline`): the `512`
//! and the default `1024_cascade` pipeline types, and Pixal3D, which is the same
//! cascade with its own flow models and image conditioning (`pixal.rs`).
//!
//! Models are loaded one stage at a time and dropped right after use, so the
//! peak memory is one 1.3B flow model plus activations.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context};
use mlx_rs::{random, Array};
use serde::Deserialize;

use crate::birefnet::BiRefNet;
use crate::dinov3::DinoV3;
use crate::flow::FlowDit;
use crate::hub;
use crate::imageops::{crop_premultiply, limit_size, resize_lanczos, Image8};
use crate::models::{BIREFNET_REPO, TURBO_REPO};
use crate::naf::Naf;
use crate::pixal::{self, Camera, PIXAL3D_REPO};
use crate::sampler::{sample, DitDenoiser, SamplerParams};
use crate::slat_decoder::{dual_grid_fields, DualGridFields, SlatDecoder};
use crate::sparse::{Layout, SparseTensor};
use crate::ss_decoder::{occupancy_coords, SsDecoder};
use crate::Result;

pub const TRELLIS_REPO: &str = "microsoft/TRELLIS.2-4B";
pub const DINOV3_REPO: &str = "facebook/dinov3-vitl16-pretrain-lvd1689m";

#[derive(Debug, Clone, Deserialize)]
struct SamplerEntry {
    params: SamplerParams,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Normalization {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct PipelineArgs {
    models: std::collections::HashMap<String, String>,
    sparse_structure_sampler: SamplerEntry,
    shape_slat_sampler: SamplerEntry,
    tex_slat_sampler: SamplerEntry,
    shape_slat_normalization: Normalization,
    tex_slat_normalization: Normalization,
}

#[derive(Debug, Clone, Deserialize)]
struct PipelineFile {
    args: PipelineArgs,
}

/// `pipeline_type` of the original `run`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineType {
    /// Everything at 512 (32^3 latent grid).
    P512,
    /// Shape at 512, upsampled to a 64^3 token grid and resampled with the 1024
    /// models, decoded at 1024 (the original default).
    Cascade1024,
    /// Pixal3D's `1024_cascade`.
    Pixal3d,
}

impl std::str::FromStr for PipelineType {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "512" => Ok(Self::P512),
            "1024_cascade" => Ok(Self::Cascade1024),
            "pixal3d" => Ok(Self::Pixal3d),
            _ => bail!("unknown pipeline type {s:?} (expected 512, 1024_cascade or pixal3d)"),
        }
    }
}

/// User-facing options.
#[derive(Debug, Clone)]
pub struct Options {
    pub seed: u64,
    /// Override the number of sampling steps of every stage.
    pub steps: Option<usize>,
    pub dinov3_repo: String,
    pub pipeline_type: PipelineType,
    /// Background removal model for inputs without transparency (BiRefNet
    /// architecture, for example `briaai/RMBG-2.0` as in the original pipeline.json).
    pub rembg_repo: String,
    /// Horizontal field of view of the photo in degrees. Only Pixal3D uses it.
    pub fov: f32,
    /// Distilled shape flows and second order steps: about half the time, the finest detail gets softer.
    pub turbo: bool,
}

/// Freed buffers MLX may keep for reuse, in bytes. Without a limit it kept everything: 12 GB at the peak for work that
/// needs 5, and not faster.
const CACHE: usize = 1_000_000_000;

/// A normal lens. Phones see about 65 degrees, product renders often 30.
pub const DEFAULT_FOV: f32 = 40.0;

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: 42,
            steps: None,
            dinov3_repo: DINOV3_REPO.to_string(),
            pipeline_type: PipelineType::Cascade1024,
            rembg_repo: BIREFNET_REPO.to_string(),
            fov: DEFAULT_FOV,
            turbo: false,
        }
    }
}

/// Everything the mesh stage needs.
pub struct Generated {
    /// Final shape-decoder voxels at `resolution`, `(x, y, z)`.
    pub coords: Vec<[i32; 3]>,
    pub resolution: i32,
    pub fields: DualGridFields,
    /// `[N, 6]` PBR attributes (base colour RGB, metallic, roughness, alpha) in `0..1`,
    /// for the same voxels as `coords`.
    pub attrs: Vec<f32>,
    /// The grid is Y up (Pixal3D) instead of Z up (TRELLIS.2).
    pub y_up: bool,
}

/// What a flow model is conditioned on.
pub struct Cond {
    pub tokens: Array,
    pub projected: Option<Array>,
}

pub struct Pipeline {
    args: PipelineArgs,
    pub opts: Options,
}

fn timed<T>(label: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let t0 = Instant::now();
    let _ = mlx_rs::memory::reset_peak_memory();
    let out = f()?;
    let peak = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1e9;
    tracing::info!("{label}: {:.2}s, {peak:.1} GB", t0.elapsed().as_secs_f32());
    Ok(out)
}

/// Every cell of an `n^3` grid.
fn dense_grid(n: i32) -> Vec<[i32; 3]> {
    (0..n).flat_map(|i| (0..n).flat_map(move |j| (0..n).map(move |k| [i, j, k]))).collect()
}

fn release() {
    let _ = mlx_rs::memory::clear_cache();
}

impl Pipeline {
    pub fn new(opts: Options) -> Result<Self> {
        let read = |repo: &str| -> Result<PipelineArgs> {
            let path = hub::resolve(repo, "pipeline.json")?;
            let file: PipelineFile = serde_json::from_str(&std::fs::read_to_string(&path)?).context("parsing pipeline.json")?;
            Ok(file.args)
        };
        let mut args = read(TRELLIS_REPO)?;
        if opts.pipeline_type == PipelineType::Pixal3d {
            // Its decoders are the same files as TRELLIS.2's, so only the flow models are its own.
            let mut own = read(PIXAL3D_REPO)?;
            own.models.retain(|name, _| name.contains("flow_model"));
            own.models.values_mut().for_each(|path| *path = format!("{PIXAL3D_REPO}/{path}"));
            args.models.retain(|name, _| !name.contains("flow_model"));
            own.models.extend(args.models);
            args = own;
        } else if opts.turbo {
            for (name, path) in args.models.iter_mut().filter(|(name, _)| name.starts_with("shape_slat_flow_model")) {
                anyhow::ensure!(path.starts_with("ckpts/"), "unexpected path {path} for {name}");
                *path = format!("{TURBO_REPO}/{path}");
            }
            // The settings these weights were distilled for.
            let shape = &mut args.shape_slat_sampler.params;
            (shape.steps, shape.guidance_strength) = (4, 1.0);
            // Closer to the converged solution than the original's 12 Euler steps (`examples/sampler_sweep.rs`).
            // The structure stage does not take fewer steps well, so it stays as it is.
            let texture = &mut args.tex_slat_sampler.params;
            (texture.steps, texture.multistep) = (6, true);
        }
        mlx_rs::memory::set_cache_limit(CACHE)?;
        Ok(Self { args, opts })
    }

    fn ckpt(&self, name: &str) -> Result<(PathBuf, PathBuf)> {
        let reference = self.args.models.get(name).with_context(|| format!("pipeline.json has no model {name}"))?;
        Ok((hub::resolve_ckpt(TRELLIS_REPO, reference, "json")?, hub::resolve_ckpt(TRELLIS_REPO, reference, "safetensors")?))
    }

    fn params(&self, p: &SamplerEntry) -> SamplerParams {
        let mut p = p.params.clone();
        if let Some(s) = self.opts.steps {
            p.steps = s;
        }
        p
    }

    /// Background-free RGB input for the encoder (`preprocess_image`).
    pub fn preprocess(&self, img: &Image8) -> Result<Image8> {
        let mut img = limit_size(img);
        if !img.has_alpha() {
            let model = timed("load BiRefNet", || BiRefNet::from_repo(&self.opts.rembg_repo))?;
            img = timed("remove background", || model.remove_background(&img))?;
            drop(model);
            release();
        }
        crop_premultiply(&img, if self.opts.pipeline_type == PipelineType::Pixal3d { 1.1 } else { 1.0 })
    }

    /// The photo's camera, narrowed to the part of `image` that `crop` shows.
    fn camera(&self, image: &Image8, crop: &Image8) -> Camera {
        let photo = (self.opts.fov.to_radians() / 2.0).tan();
        // ponytail: ignores that an object away from the middle is seen at an angle.
        Camera { tan_half: photo * crop.width as f32 / limit_size(image).width as f32 }
    }

    /// DINOv3 features of `rgb` at each of `sizes` (`get_cond`).
    pub fn encode_image(&self, rgb: &Image8, sizes: &[usize]) -> Result<Vec<Array>> {
        let path = hub::resolve(&self.opts.dinov3_repo, "model.safetensors")?;
        let model = timed("load DINOv3", || DinoV3::from_file(&path))?;
        let conds = sizes
            .iter()
            .map(|&size| {
                let img = resize_lanczos(rgb, size, size);
                timed(&format!("DINOv3 encode {size}"), || {
                    let c = model.encode(&img.data, size as i32)?;
                    c.eval()?;
                    Ok(c)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        drop(model);
        release();
        Ok(conds)
    }

    fn load_flow(&self, name: &str) -> Result<FlowDit> {
        let (cfg, w) = self.ckpt(name)?;
        timed(&format!("load {name}"), || FlowDit::from_files(&cfg, &w))
    }

    /// Stage 1: occupied voxels at 32^3.
    pub fn sample_structure(&self, cond: &Cond, key: &Array, progress: &mut dyn FnMut(&str, usize, usize)) -> Result<Vec<[i32; 3]>> {
        let model = self.load_flow("sparse_structure_flow_model")?;
        let res = model.cfg.resolution;
        let ch = model.cfg.in_channels;
        let noise = random::normal::<f32>(&[1, res * res * res, ch][..], None, None, key)?;
        let grid = dense_grid(res);
        let z = timed("sample sparse structure", || {
            let mut d = DitDenoiser::new(&model, &cond.tokens, &grid, None)?.with_projected(cond.projected.clone())?;
            sample(&mut d, &noise, &self.params(&self.args.sparse_structure_sampler), |i, n| progress("structure", i, n))
        })?;
        drop(model);
        release();

        let reference = self.args.models.get("sparse_structure_decoder").context("no sparse_structure_decoder")?;
        let path = hub::resolve_ckpt(TRELLIS_REPO, reference, "safetensors")?;
        let dec = SsDecoder::from_file(&path, true)?;
        let logits = timed("decode sparse structure", || dec.forward(&z.reshape(&[1, res, res, res, ch])?))?;
        let coords = occupancy_coords(&logits, 32)?;
        drop(dec);
        release();
        tracing::info!("sparse structure: {} voxels", coords.len());
        if coords.is_empty() {
            bail!("the structure stage produced no voxels");
        }
        Ok(coords)
    }

    fn sample_slat(
        &self,
        name: &str,
        cond: &Cond,
        coords: &[[i32; 3]],
        concat: Option<Array>,
        params: SamplerParams,
        key: &Array,
        label: &str,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Array> {
        let model = self.load_flow(name)?;
        let n = coords.len() as i32;
        let out_ch = model.cfg.out_channels;
        let noise = random::normal::<f32>(&[1, n, out_ch][..], None, None, key)?;
        let x = timed(&format!("sample {label}"), || {
            let mut d = DitDenoiser::new(&model, &cond.tokens, coords, concat)?.with_projected(cond.projected.clone())?;
            sample(&mut d, &noise, &params, |i, t| progress(label, i, t))
        })?;
        drop(model);
        release();
        Ok(x)
    }

    fn shape_decoder(&self) -> Result<SlatDecoder> {
        let (c, w) = self.ckpt("shape_slat_decoder")?;
        timed("load shape decoder", || SlatDecoder::from_files(&c, &w))
    }

    /// High resolution token set of the cascade: the low resolution latent is run
    /// through the first four decoder stages (32 -> 512) and the occupied voxels
    /// are quantized to the `hr_resolution / 16` grid, sorted and deduplicated.
    fn cascade_coords(&self, coords: &[[i32; 3]], slat_lr: &Array, hr_resolution: i32) -> Result<Vec<[i32; 3]>> {
        let dec = self.shape_decoder()?;
        let x = SparseTensor::new(Layout::new(coords.to_vec(), 32), slat_lr.reshape(&[-1, 32])?);
        let up = timed("upsample structure", || dec.upsample_coords(&x, 4))?;
        drop(dec);
        release();
        let lr_resolution = 512.0f32;
        let grid = (hr_resolution / 16) as f32;
        let mut hr: Vec<[i32; 3]> = up.iter().map(|c| c.map(|v| ((v as f32 + 0.5) / lr_resolution * grid) as i32)).collect();
        hr.sort_unstable();
        hr.dedup();
        Ok(hr)
    }

    pub fn run(&self, image: &Image8, progress: &mut dyn FnMut(&str, usize, usize)) -> Result<Generated> {
        let cascade = self.opts.pipeline_type != PipelineType::P512;
        let pixal = self.opts.pipeline_type == PipelineType::Pixal3d;
        let rgb = self.preprocess(image)?;
        let camera = self.camera(image, &rgb);
        let tokens = self.encode_image(&rgb, if cascade { &[512, 1024] } else { &[512] })?;
        // `upsampled`: size of the sharpened feature map Pixal3D reads besides the plain one.
        let cond = |hr: bool, coords: &[[i32; 3]], grid: i32, upsampled: Option<i32>| -> Result<Cond> {
            let t = &tokens[hr as usize];
            if !pixal {
                return Ok(Cond { tokens: t.clone(), projected: None });
            }
            let c = timed("project features", || {
                let naf = upsampled.map(|_| Naf::new()).transpose()?;
                pixal::condition(&rgb, if hr { 1024 } else { 512 }, t, coords, grid, camera, naf.as_ref().zip(upsampled))
            })?;
            release();
            Ok(Cond { tokens: c.global, projected: Some(c.projected) })
        };
        let root = random::key(self.opts.seed)?;
        let (k0, rest) = random::split(&root, 2)?;
        let (k1, rest) = random::split(&rest, 2)?;
        let (k2, k3) = random::split(&rest, 2)?;
        let keys = [k0, k1, k2, k3];
        let key = |i: usize| -> Result<Array> { Ok(keys[i].clone()) };

        let coords = self.sample_structure(&cond(false, &dense_grid(16), 16, None)?, &key(0)?, progress)?;

        let shape_norm = &self.args.shape_slat_normalization;
        let mean = Array::from_slice(&shape_norm.mean, &[1, 1, shape_norm.mean.len() as i32]);
        let std = Array::from_slice(&shape_norm.std, &[1, 1, shape_norm.std.len() as i32]);
        let shape_params = self.params(&self.args.shape_slat_sampler);
        let shape_lr_n = self.sample_slat(
            "shape_slat_flow_model_512",
            &cond(false, &coords, 32, Some(512))?,
            &coords,
            None,
            shape_params.clone(),
            &key(1)?,
            "shape",
            progress,
        )?;

        let (coords, grid, resolution, shape_n, tex_model) = match cascade {
            false => (coords, 32, 512, shape_lr_n, "tex_slat_flow_model_512"),
            true => {
                let slat_lr = &(&shape_lr_n * &std) + &mean;
                let hr_resolution = 1024;
                let hr_coords = self.cascade_coords(&coords, &slat_lr, hr_resolution)?;
                tracing::info!("cascade: {} tokens at 32^3 -> {} tokens at 64^3", coords.len(), hr_coords.len());
                drop(slat_lr);
                let shape_n = self.sample_slat(
                    "shape_slat_flow_model_1024",
                    &cond(true, &hr_coords, 64, Some(512))?,
                    &hr_coords,
                    None,
                    shape_params,
                    &key(2)?,
                    "shape 1024",
                    progress,
                )?;
                (hr_coords, hr_resolution / 16, hr_resolution, shape_n, "tex_slat_flow_model_1024")
            }
        };
        let shape_slat = &(&shape_n * &std) + &mean;

        let tex_norm = &self.args.tex_slat_normalization;
        let tmean = Array::from_slice(&tex_norm.mean, &[1, 1, tex_norm.mean.len() as i32]);
        let tstd = Array::from_slice(&tex_norm.std, &[1, 1, tex_norm.std.len() as i32]);
        let tex_n = self.sample_slat(
            tex_model,
            &cond(cascade, &coords, grid, Some(1024))?,
            &coords,
            Some(shape_n.clone()),
            self.params(&self.args.tex_slat_sampler),
            &key(3)?,
            "texture",
            progress,
        )?;
        let tex_slat = &(&tex_n * &tstd) + &tmean;

        let layout = Layout::new(coords, grid);
        let shape_dec = self.shape_decoder()?;
        let shape = timed("decode shape", || shape_dec.forward(&SparseTensor::new(layout.clone(), shape_slat.reshape(&[-1, 32])?), None))?;
        let fields = dual_grid_fields(&shape.out.feats, shape_dec.cfg.voxel_margin)?;
        let out_layout = shape.out.layout.clone();
        drop(shape_dec);
        release();

        let (tc, tw) = self.ckpt("tex_slat_decoder")?;
        let tex_dec = timed("load texture decoder", || SlatDecoder::from_files(&tc, &tw))?;
        let tex = timed("decode texture", || {
            tex_dec.forward(&SparseTensor::new(layout.clone(), tex_slat.reshape(&[-1, 32])?), Some(&shape.subs))
        })?;
        let attrs = (&tex.out.feats.as_dtype(mlx_rs::Dtype::Float32)? * 0.5f32) + 0.5f32;
        attrs.eval()?;
        anyhow::ensure!(tex.out.layout.coords == out_layout.coords, "texture voxels differ from shape voxels");
        drop(tex_dec);
        release();
        tracing::info!("decoded {} voxels at {resolution}^3", out_layout.coords.len());

        Ok(Generated { coords: out_layout.coords.clone(), resolution, fields, attrs: attrs.as_slice::<f32>().to_vec(), y_up: pixal })
    }
}
