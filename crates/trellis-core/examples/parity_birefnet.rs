//! Compares the Rust BiRefNet background removal against `parity/ref_birefnet.py`.
//! `PARITY_REF_INPUT=1` feeds the reference's 1024 input bytes (isolates the network).

use std::path::Path;
use std::time::Instant;

use trellis_core::birefnet::{BiRefNet, SIZE};
use trellis_core::imageops::{limit_size, resize, Filter, Image8};
use trellis_core::models::BIREFNET_REPO;
use trellis_core::weights::Weights;
use trellis_core::Result;

fn mismatches(a: &[u8], b: &[u8]) -> (usize, i32) {
    assert_eq!(a.len(), b.len(), "size mismatch");
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let m = a.iter().zip(b).map(|(&x, &y)| (x as i32 - y as i32).abs()).max().unwrap_or(0);
    (n, m)
}

fn main() -> Result<()> {
    trellis_core::init();
    let repo = std::env::args().nth(1).unwrap_or_else(|| BIREFNET_REPO.to_string());
    let data = Weights::load("parity/data/birefnet.safetensors")?;
    let images = std::fs::read_to_string("parity/data/birefnet_images.txt")?;
    let t0 = Instant::now();
    let model = BiRefNet::from_repo(&repo)?;
    println!("load: {:.2}s", t0.elapsed().as_secs_f32());
    for (i, path) in images.lines().enumerate() {
        let img = limit_size(&Image8::open(Path::new(path))?).to_rgb();
        let want: Vec<u8> = data.get(&format!("limited{i}"))?.to_vec_cast()?;
        let (n, m) = mismatches(&img.data, &want);
        println!("image {i} ({}x{}): limited input {n} bytes differ (max {m})", img.width, img.height);

        let mut input = BiRefNet::input_image(&img);
        let want_in: Vec<u8> = data.get(&format!("in1024_{i}"))?.to_vec_cast()?;
        let (n, m) = mismatches(&input.data, &want_in);
        println!("  1024 input: {n} bytes differ (max {m})");
        if std::env::var_os("PARITY_REF_INPUT").is_some() {
            input.data = want_in;
        }

        mlx_rs::memory::reset_peak_memory()?;
        let t0 = Instant::now();
        let pred = model.predict_raw(&input)?;
        let dt = t0.elapsed().as_secs_f32();
        let peak = mlx_rs::memory::peak_memory()? as f64 / (1u64 << 30) as f64;
        let want_pred = data.get(&format!("pred{i}"))?.as_dtype(mlx_rs::Dtype::Float32)?;
        want_pred.eval()?;
        let want_pred = want_pred.as_slice::<f32>();
        let (mut max, mut sum) = (0f32, 0f64);
        for (a, b) in pred.iter().zip(want_pred) {
            let d = (a - b).abs();
            max = max.max(d);
            sum += d as f64;
        }
        println!("  sigmoid mask: max|diff|={max:.3e} mean|diff|={:.3e} ({dt:.2}s, peak {peak:.2} GiB)", sum / pred.len() as f64);

        let mask = Image8 { width: SIZE, height: SIZE, channels: 1, data: pred.iter().map(|&v| (v * 255.0) as u8).collect() };
        let want_m: Vec<u8> = data.get(&format!("mask1024_{i}"))?.to_vec_cast()?;
        let (n, m) = mismatches(&mask.data, &want_m);
        let saturated = mask.data.iter().zip(&want_m).filter(|(a, b)| a != b && (**a).max(**b) == 255).count();
        println!("  uint8 mask 1024: {n} pixels differ (max {m}), {saturated} of them 254 vs 255");
        // Isolates the final bicubic resize: the reference mask through the Rust resize.
        let ref_mask = Image8 { width: SIZE, height: SIZE, channels: 1, data: want_m };
        let want_a: Vec<u8> = data.get(&format!("alpha{i}"))?.to_vec_cast()?;
        let (n, m) = mismatches(&resize(&ref_mask, img.width, img.height, Filter::Bicubic).data, &want_a);
        println!("  bicubic resize of the reference mask: {n} pixels differ (max {m})");
        let alpha = resize(&mask, img.width, img.height, Filter::Bicubic);
        let (n, m) = mismatches(&alpha.data, &want_a);
        println!("  final alpha: {n} of {} pixels differ (max {m})", alpha.data.len());
        if i == 0 {
            let rgba = model.remove_background(&img)?;
            rgba.save_png(Path::new("out/birefnet_parity0.png"))?;
        }
    }
    Ok(())
}
