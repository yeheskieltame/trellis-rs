//! Compares the Rust shape SLat decoder against `parity/ref_decoder.py`.
//! The reference subdivisions are forced, so the voxel sets are identical and
//! the features can be compared one to one.

use mlx_rs::Dtype;
use trellis_core::hub;
use trellis_core::slat_decoder::SlatDecoder;
use trellis_core::sparse::{Layout, SparseTensor, Subdivision};
use trellis_core::weights::Weights;
use trellis_core::Result;

fn coords_of(a: &mlx_rs::Array) -> Result<Vec<[i32; 3]>> {
    let v: Vec<i32> = a.as_dtype(Dtype::Int32)?.to_vec_cast()?;
    Ok(v.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect())
}

fn main() -> Result<()> {
    trellis_core::init();
    let data = Weights::load("parity/data/decoder.safetensors")?;
    let fp32 = data.get("fp32")?.as_dtype(Dtype::Int32)?.item_cast::<i32>() == 1;
    let cfg = hub::resolve("microsoft/TRELLIS.2-4B", "ckpts/shape_dec_next_dc_f16c32_fp16.json")?;
    let w = hub::resolve("microsoft/TRELLIS.2-4B", "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors")?;
    let (name, mut c) = SlatDecoder::read_config(&cfg)?;
    c.use_fp16 = !fp32;
    let dec = SlatDecoder::load(name, c, &Weights::load(&w)?)?;

    let mut guide = Vec::new();
    for i in 0..4 {
        let flags: Vec<u8> = data.get(&format!("sub{i}"))?.to_vec_cast()?;
        let mask = flags.as_chunks::<8>().0.iter().map(|c| c.iter().enumerate().fold(0u8, |m, (s, &f)| m | ((f & 1) << s))).collect();
        guide.push(Subdivision { mask });
    }

    let coords = coords_of(&data.get("coords")?)?;
    let x = SparseTensor::new(Layout::new(coords, 32), data.get("feats")?);
    let run = || -> Result<_> {
        let t0 = std::time::Instant::now();
        let out = dec.forward(&x, Some(&guide))?;
        out.out.feats.eval()?;
        println!("decode ({}): {:.3}s", if fp32 { "fp32" } else { "fp16" }, t0.elapsed().as_secs_f32());
        Ok(out)
    };
    let out = if std::env::var("PARITY_CPU").is_ok() { mlx_rs::with_device(mlx_rs::Device::cpu(), run)? } else { run()? };

    let want_coords = coords_of(&data.get("out_coords")?)?;
    println!("out voxels: rust {} ref {} identical coords: {}", out.out.len(), want_coords.len(), want_coords == out.out.layout.coords);
    let want = data.get("out_feats")?;
    let got = out.out.feats.as_dtype(Dtype::Float32)?;
    let diff = (&got - &want).abs()?;
    println!(
        "out feats: max|diff|={:.5} mean|diff|={:.6} mean|ref|={:.5}",
        diff.max(None)?.item_cast::<f32>(),
        diff.mean(None)?.item_cast::<f32>(),
        want.abs()?.mean(None)?.item_cast::<f32>()
    );
    Ok(())
}
