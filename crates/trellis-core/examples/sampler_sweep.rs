//! How many steps does a stage need? Compares cheap sampler settings with a converged solution of the
//! same flow, next to the error the original's 12 Euler steps make.
//! Usage: sampler_sweep <photo.png> structure|texture

use std::collections::HashSet;
use std::time::Instant;

use trellis_core::flow::FlowDit;
use trellis_core::hub::{resolve, resolve_ckpt};
use trellis_core::imageops::Image8;
use trellis_core::models::TRELLIS_IMAGE_LARGE_REPO;
use trellis_core::pipeline::{Options, Pipeline, TRELLIS_REPO};
use trellis_core::sampler::{sample, DitDenoiser, SamplerParams};
use trellis_core::ss_decoder::{occupancy_coords, SsDecoder};
use trellis_core::{Array, Result};

fn flow(repo: &str, name: &str) -> Result<FlowDit> {
    FlowDit::from_files(&resolve(repo, &format!("ckpts/{name}.json"))?, &resolve(repo, &format!("ckpts/{name}.safetensors"))?)
}

fn noise(n: usize, c: i32, seed: u64) -> Result<Array> {
    Ok(mlx_rs::random::normal::<f32>(&[1, n as i32, c][..], None, None, &mlx_rs::random::key(seed)?)?)
}

fn error(a: &Array, truth: &Array) -> Result<f32> {
    let rms = |x: &Array| -> Result<f32> { Ok(x.square()?.mean(None)?.item_cast::<f32>().sqrt()) };
    Ok(rms(&(a - truth))? / rms(truth)?)
}

fn main() -> Result<()> {
    trellis_core::init();
    let args: Vec<String> = std::env::args().collect();
    let pipe = Pipeline::new(Options::default())?;
    let rgb = pipe.preprocess(&Image8::open(args[1].as_ref())?)?;
    let cond = pipe.encode_image(&rgb, &[512])?.remove(0);
    let grid: Vec<[i32; 3]> = (0..4096).map(|i| [i / 256, i / 16 % 16, i % 16]).collect();
    let p = |steps, multistep| SamplerParams {
        steps,
        guidance_strength: 7.5,
        guidance_rescale: 0.7,
        guidance_interval: [0.6, 1.0],
        rescale_t: 5.0,
        multistep,
    };
    let ss = flow(TRELLIS_REPO, "ss_flow_img_dit_1_3B_64_bf16")?;
    let decoder = SsDecoder::from_file(&resolve_ckpt(TRELLIS_IMAGE_LARGE_REPO, "ckpts/ss_dec_conv3d_16l8_fp16", "safetensors")?, true)?;
    let voxels = |z: &Array| -> Result<Vec<[i32; 3]>> { occupancy_coords(&decoder.forward(&z.reshape(&[1, 16, 16, 16, 8])?)?, 32) };
    let mut d = DitDenoiser::new(&ss, &cond, &grid, None)?;
    if args[2] == "structure" {
        let start = noise(4096, 8, 42)?;
        let truth = sample(&mut d, &start, &p(24, true), |_, _| ())?;
        let real: HashSet<_> = voxels(&truth)?.into_iter().collect();
        for (steps, multistep) in [(12, false), (8, true), (6, true)] {
            let t = Instant::now();
            let z = sample(&mut d, &start, &p(steps, multistep), |_, _| ())?;
            let s = t.elapsed().as_secs_f32();
            let v = voxels(&z)?;
            let both = v.iter().filter(|c| real.contains(*c)).count();
            let iou = both as f32 / (v.len() + real.len() - both) as f32;
            println!("{steps:>2} steps multistep={multistep:<5}: {s:>5.1}s error {:.3} voxel IoU {iou:.3}", error(&z, &truth)?);
        }
        return Ok(());
    }
    let coords = voxels(&sample(&mut d, &noise(4096, 8, 42)?, &p(12, false), |_, _| ())?)?;
    drop(d);
    drop(ss);
    let plain = |steps, multistep| SamplerParams { guidance_strength: 1.0, rescale_t: 3.0, ..p(steps, multistep) };
    let shape = flow(TRELLIS_REPO, "slat_flow_img2shape_dit_1_3B_512_bf16")?;
    let mut d = DitDenoiser::new(&shape, &cond, &coords, None)?;
    let latent =
        sample(&mut d, &noise(coords.len(), 32, 43)?, &SamplerParams { guidance_rescale: 0.5, rescale_t: 3.0, ..p(12, false) }, |_, _| ())?;
    drop(d);
    drop(shape);
    let tex = flow(TRELLIS_REPO, "slat_flow_imgshape2tex_dit_1_3B_512_bf16")?;
    let mut d = DitDenoiser::new(&tex, &cond, &coords, Some(latent))?;
    let start = noise(coords.len(), 32, 44)?;
    let truth = sample(&mut d, &start, &plain(24, true), |_, _| ())?;
    println!("{} tokens", coords.len());
    for (steps, multistep) in [(12, false), (8, true), (6, true), (5, true), (4, true)] {
        let t = Instant::now();
        let z = sample(&mut d, &start, &plain(steps, multistep), |_, _| ())?;
        println!("{steps:>2} steps multistep={multistep:<5}: {:>5.1}s error {:.3}", t.elapsed().as_secs_f32(), error(&z, &truth)?);
    }
    Ok(())
}
