//! Compares the Rust flow DiT against `parity/ref_flow.py` (upstream PyTorch code).

use trellis_core::flow::{FlowConfig, FlowDit};
use trellis_core::hub;
use trellis_core::weights::Weights;
use trellis_core::Result;

fn main() -> Result<()> {
    trellis_core::init();
    let data = Weights::load("parity/data/flow.safetensors")?;
    let blocks = data.get("num_blocks")?.as_dtype(mlx_rs::Dtype::Int32)?.item_cast::<i32>() as usize;
    let cfg_path = hub::resolve("microsoft/TRELLIS.2-4B", "ckpts/ss_flow_img_dit_1_3B_64_bf16.json")?;
    let w_path = hub::resolve("microsoft/TRELLIS.2-4B", "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors")?;
    let mut cfg = FlowConfig::from_file(&cfg_path)?;
    cfg.num_blocks = blocks;
    if data.contains("fp32") && data.get("fp32")?.as_dtype(mlx_rs::Dtype::Int32)?.item_cast::<i32>() == 1 {
        cfg.dtype = Some("float32".into());
    }
    let model = FlowDit::load(cfg, &Weights::load(&w_path)?)?;

    let x = data.get("x")?;
    let t: Vec<f32> = data.get("t")?.as_dtype(mlx_rs::Dtype::Float32)?.to_vec_cast()?;
    let cond = data.get("cond")?;
    let want = data.get("out")?.as_dtype(mlx_rs::Dtype::Float32)?;

    let grid: Vec<[i32; 3]> = (0..16).flat_map(|i| (0..16).flat_map(move |j| (0..16).map(move |k| [i, j, k]))).collect();
    let rope = model.rope(&grid);
    let ctx = model.prepare_context(&cond)?;
    let got = if std::env::var("PARITY_CPU").is_ok() {
        mlx_rs::with_device(mlx_rs::Device::cpu(), || -> Result<_> {
            let ctx = model.prepare_context(&cond)?;
            model.forward(&x, &t, &ctx, rope.as_ref())
        })?
    } else {
        model.forward(&x, &t, &ctx, rope.as_ref())?
    };
    got.eval()?;

    let diff = (&got - &want).abs()?;
    let max_abs = diff.max(None)?.item_cast::<f32>();
    let mean_abs = diff.mean(None)?.item_cast::<f32>();
    let scale = want.abs()?.mean(None)?.item_cast::<f32>();
    println!("blocks={blocks} max|diff|={max_abs:.5} mean|diff|={mean_abs:.6} mean|ref|={scale:.5} rel={:.5}", mean_abs / scale);
    Ok(())
}
