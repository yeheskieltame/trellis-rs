//! Compares the Rust DiT (full depth, float32) against `parity/ref_slat_flow.py`.
//! Usage: parity_slat_flow [ckpt name]

use mlx_rs::Dtype;
use trellis_core::flow::{FlowConfig, FlowDit};
use trellis_core::hub;
use trellis_core::weights::Weights;
use trellis_core::Result;

fn main() -> Result<()> {
    trellis_core::init();
    let name = std::env::args().nth(1).unwrap_or_else(|| "slat_flow_imgshape2tex_dit_1_3B_1024_bf16".into());
    let data = Weights::load("parity/data/slat_flow.safetensors")?;
    let repo = "microsoft/TRELLIS.2-4B";
    let mut cfg = FlowConfig::from_file(&hub::resolve(repo, &format!("ckpts/{name}.json"))?)?;
    cfg.dtype = Some("float32".into());
    let model = FlowDit::load(cfg, &Weights::load(&hub::resolve(repo, &format!("ckpts/{name}.safetensors"))?)?)?;
    let flat: Vec<i32> = data.get("coords")?.as_dtype(Dtype::Int32)?.to_vec_cast()?;
    let coords: Vec<[i32; 3]> = flat.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect();
    let mut x = data.get("x")?.expand_dims(0)?;
    if data.contains("concat") {
        x = mlx_rs::ops::concatenate(&[x, data.get("concat")?.expand_dims(0)?], -1)?;
    }
    let ctx = model.prepare_context(&data.get("cond")?)?;
    let got = model.forward(&x, &[700.0], &ctx, model.rope(&coords).as_ref())?.squeeze_axes(&[0])?;
    let want = data.get("out")?;
    let diff = (&got - &want).abs()?;
    let mean = diff.mean(None)?.item_cast::<f32>();
    let scale = want.abs()?.mean(None)?.item_cast::<f32>();
    println!(
        "{name}: {} tokens, max|diff|={:.6} mean|diff|={mean:.7} rel={:.2e}",
        coords.len(),
        diff.max(None)?.item_cast::<f32>(),
        mean / scale
    );
    Ok(())
}
