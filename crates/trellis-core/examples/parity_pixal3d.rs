//! Compares Pixal3D's own parts against `parity/ref_pixal3d.py`. Usage: parity_pixal3d naf|flow

use mlx_rs::{ops, Array, Dtype};
use trellis_core::flow::{FlowConfig, FlowDit};
use trellis_core::imageops::Image8;
use trellis_core::pixal::{condition, Camera, PIXAL3D_REPO};
use trellis_core::weights::Weights;
use trellis_core::{hub, naf::Naf, Result};

fn report(name: &str, got: &Array, want: &Array) -> Result<()> {
    let diff = (got - want).abs()?;
    let mean = diff.mean(None)?.item_cast::<f32>();
    println!(
        "{name}: {:?} max|diff|={:.6} mean|diff|={mean:.7} rel={:.2e}",
        want.shape(),
        diff.max(None)?.item_cast::<f32>(),
        mean / want.abs()?.mean(None)?.item_cast::<f32>()
    );
    Ok(())
}

fn main() -> Result<()> {
    trellis_core::init();
    if std::env::args().nth(1).as_deref() == Some("naf") {
        let data = Weights::load("parity/data/pixal3d_cond.safetensors")?;
        let naf = Naf::new()?;
        for (name, size, target, grid) in [("a", 512usize, 512, 32), ("b", 1024, 512, 64)] {
            let d = data.sub(name);
            let rgb: Vec<f32> = d.get("rgb")?.to_vec_cast()?;
            let rgb = Image8 { width: size, height: size, channels: 3, data: rgb.iter().map(|&v| v as u8).collect() };
            let feats = d.get("feats")?;
            let c = feats.dim(2);
            let tokens = ops::concatenate(&[&ops::zeros::<f32>(&[1, 5, c])?, &feats.reshape(&[1, -1, c])?], 1)?;
            tokens.eval()?;
            let index: Vec<f32> = d.get("index")?.to_vec_cast()?;
            let coords: Vec<[i32; 3]> = index
                .iter()
                .map(|&i| {
                    let i = i as i32;
                    [i / grid / grid, i / grid % grid, i % grid]
                })
                .collect();
            let cam = Camera { tan_half: 0.25f32.tan() };
            let got = condition(&rgb, size, &tokens, &coords, grid, cam, Some((&naf, target)))?.projected.squeeze_axes(&[0])?;
            let (g, w) = (got.split_equal(2, 1)?, d.get("out")?.split_equal(2, 1)?);
            report(&format!("{name} plain features"), &g[0], &w[0])?;
            report(&format!("{name} NAF features"), &g[1], &w[1])?;
        }
        return Ok(());
    }
    let data = Weights::load("parity/data/pixal3d_flow.safetensors")?;
    for (key, name) in [("ss", "ss_flow_img_dit_1_3B_64_bf16"), ("tex", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16")] {
        let d = data.sub(key);
        let mut cfg = FlowConfig::from_file(&hub::resolve(PIXAL3D_REPO, &format!("ckpts/{name}.json"))?)?;
        cfg.dtype = Some("float32".into());
        let model = FlowDit::load(cfg, &Weights::load(&hub::resolve(PIXAL3D_REPO, &format!("ckpts/{name}.safetensors"))?)?)?;
        let flat: Vec<i32> = d.get("coords")?.as_dtype(Dtype::Int32)?.to_vec_cast()?;
        let coords: Vec<[i32; 3]> = flat.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect();
        let ctx = model.prepare_context(&d.get("cond")?)?;
        let proj = d.get("proj")?.expand_dims(0)?;
        let got = model.forward_projected(&d.get("x")?.expand_dims(0)?, &[700.0], &ctx, Some(&proj), model.rope(&coords).as_ref())?;
        report(name, &got.squeeze_axes(&[0])?, &d.get("out")?)?;
    }
    Ok(())
}
