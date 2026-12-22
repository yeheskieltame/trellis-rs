//! Compares Rust preprocessing + DINOv3 against `parity/ref_dino.py`.

use std::path::Path;

use mlx_rs::Dtype;
use trellis_core::dinov3::DinoV3;
use trellis_core::hub;
use trellis_core::imageops::{crop_premultiply, limit_size, resize_lanczos, Image8};
use trellis_core::weights::Weights;
use trellis_core::Result;

fn mismatches(a: &[u8], b: &[u8]) -> (usize, i32) {
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let m = a.iter().zip(b).map(|(&x, &y)| (x as i32 - y as i32).abs()).max().unwrap_or(0);
    (n, m)
}

fn main() -> Result<()> {
    trellis_core::init();
    let size: usize = std::env::var("PARITY_SIZE").ok().map(|s| s.parse().unwrap()).unwrap_or(512);
    let data = Weights::load(if size == 512 {
        "parity/data/dino.safetensors".to_string()
    } else {
        format!("parity/data/dino{size}.safetensors")
    })?;
    let images = std::fs::read_to_string("parity/data/dino_images.txt")?;
    let model = DinoV3::from_file(&hub::resolve("facebook/dinov3-vitl16-pretrain-lvd1689m", "model.safetensors")?)?;
    for (i, path) in images.lines().enumerate() {
        let img = Image8::open(Path::new(path))?;
        let pre = crop_premultiply(&limit_size(&img), 1.0)?;
        let want_pre: Vec<u8> = data.get(&format!("pre{i}"))?.to_vec_cast()?;
        let (n, m) = if want_pre.len() == pre.data.len() { mismatches(&pre.data, &want_pre) } else { (usize::MAX, -1) };
        println!("image {i}: preprocessed {}x{}: {n} bytes differ (max {m})", pre.width, pre.height);
        let img512 = resize_lanczos(&pre, size, size);
        let want_img: Vec<u8> = data.get(&format!("img{i}"))?.to_vec_cast()?;
        let (n, m) = mismatches(&img512.data, &want_img);
        println!("  {size} resize: {n} bytes differ (max {m})");

        let want = data.get(&format!("cond{i}"))?;
        for (label, pixels) in [("own pixels", &img512.data), ("ref pixels", &want_img)] {
            let t0 = std::time::Instant::now();
            let run = || -> Result<_> {
                let g = model.encode(pixels, size as i32)?.squeeze_axes(&[0])?.as_dtype(Dtype::Float32)?;
                g.eval()?;
                Ok(g)
            };
            let got = if std::env::var("PARITY_CPU").is_ok() { mlx_rs::with_device(mlx_rs::Device::cpu(), run)? } else { run()? };
            let dt = t0.elapsed().as_secs_f32();
            let diff = (&got - &want).abs()?;
            println!(
                "  cond ({label}): max|diff|={:.5} mean|diff|={:.6} ({dt:.2}s)",
                diff.max(None)?.item_cast::<f32>(),
                diff.mean(None)?.item_cast::<f32>()
            );
        }
    }
    Ok(())
}
