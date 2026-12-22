//! Times one flow-model step (with and without CFG batching) at a given token count.
//! Usage: bench_flow [tokens] [model ckpt name]

use std::time::Instant;

use mlx_rs::random;
use trellis_core::flow::FlowDit;
use trellis_core::hub;
use trellis_core::sampler::{Denoiser, DitDenoiser};
use trellis_core::Result;

fn main() -> Result<()> {
    trellis_core::init();
    let n: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(12000);
    let name = std::env::args().nth(2).unwrap_or_else(|| "slat_flow_img2shape_dit_1_3B_512_bf16".into());
    let repo = "microsoft/TRELLIS.2-4B";
    let t0 = Instant::now();
    let model = FlowDit::from_files(
        &hub::resolve(repo, &format!("ckpts/{name}.json"))?,
        &hub::resolve(repo, &format!("ckpts/{name}.safetensors"))?,
    )?;
    println!("load: {:.2}s", t0.elapsed().as_secs_f32());

    // n distinct voxels of a 32^3 grid, in C order.
    let stride = (32 * 32 * 32 / n).max(1);
    let coords: Vec<[i32; 3]> = (0..32 * 32 * 32).step_by(stride).take(n).map(|i| [i / 1024, (i / 32) % 32, i % 32]).collect();
    let cond = random::normal::<f32>(&[1, 1029, 1024][..], None, None, None)?;
    let x = random::normal::<f32>(&[1, coords.len() as i32, model.cfg.out_channels][..], None, None, None)?;
    let concat = if model.cfg.in_channels > model.cfg.out_channels {
        Some(random::normal::<f32>(&[1, coords.len() as i32, model.cfg.in_channels - model.cfg.out_channels][..], None, None, None)?)
    } else {
        None
    };
    let mut d = DitDenoiser::new(&model, &cond, &coords, concat)?;
    for (label, cfg) in [("warmup", true), ("cfg (batch 2)", true), ("no cfg", false), ("cfg (batch 2)", true)] {
        let t = Instant::now();
        let (p, q) = d.predict(&x, 0.7, cfg)?;
        p.eval()?;
        if let Some(q) = q {
            q.eval()?;
        }
        println!("{label}: {:.3}s  ({} tokens)", t.elapsed().as_secs_f32(), coords.len());
    }
    println!("peak memory: {:.2} GB", mlx_rs::memory::peak_memory()? as f64 / 1e9);
    Ok(())
}
