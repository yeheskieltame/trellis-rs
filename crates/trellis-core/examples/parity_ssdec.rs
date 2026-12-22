//! Compares the Rust sparse structure decoder against `parity/ref_ssdec.py` (fp32, CPU).

use trellis_core::hub;
use trellis_core::ss_decoder::SsDecoder;
use trellis_core::weights::Weights;
use trellis_core::Result;

fn main() -> Result<()> {
    trellis_core::init();
    let data = Weights::load("parity/data/ssdec.safetensors")?;
    let w = hub::resolve("microsoft/TRELLIS-image-large", "ckpts/ss_dec_conv3d_16l8_fp16.safetensors")?;
    let dec = SsDecoder::from_file(&w, false)?;
    let got = mlx_rs::with_device(mlx_rs::Device::cpu(), || dec.forward(&data.get("z")?))?;
    let want = data.get("logits")?;
    let diff = (&got - &want).abs()?;
    let agree =
        got.gt(mlx_rs::Array::from_f32(0.0))?.eq(want.gt(mlx_rs::Array::from_f32(0.0))?)?.as_dtype(mlx_rs::Dtype::Float32)?.mean(None)?;
    println!(
        "logits: max|diff|={:.6} mean|diff|={:.7} occupancy agreement={:.6}",
        diff.max(None)?.item_cast::<f32>(),
        diff.mean(None)?.item_cast::<f32>(),
        agree.item_cast::<f32>()
    );
    Ok(())
}
