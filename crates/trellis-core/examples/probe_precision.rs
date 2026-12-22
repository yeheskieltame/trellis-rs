//! Measures MLX float32 matmul and SDPA precision on the GPU against the CPU.

use mlx_rs::{fast, random, Array, Device, StreamOrDevice};

fn rel(a: &Array, b: &Array) -> f32 {
    let d = (a - b).abs().unwrap().mean(None).unwrap();
    let s = b.abs().unwrap().mean(None).unwrap();
    d.item_cast::<f32>() / s.item_cast::<f32>()
}

fn main() -> anyhow::Result<()> {
    trellis_core::init();
    let a = random::normal::<f32>(&[4096, 1536][..], None, None, None)?;
    let w = random::normal::<f32>(&[1536, 1536][..], None, None, None)?;
    let gpu = a.matmul(&w)?;
    let cpu = mlx_rs::with_device(Device::cpu(), || a.matmul(&w))?;
    gpu.eval()?;
    cpu.eval()?;
    println!("matmul f32 gpu vs cpu rel = {:.2e}", rel(&gpu, &cpu));

    let q = random::normal::<f32>(&[2, 12, 4096, 128][..], None, None, None)?;
    let k = random::normal::<f32>(&[2, 12, 4096, 128][..], None, None, None)?;
    let v = random::normal::<f32>(&[2, 12, 4096, 128][..], None, None, None)?;
    let g = fast::scaled_dot_product_attention(&q, &k, &v, 0.088, None, None)?;
    let c = mlx_rs::with_device(Device::cpu(), || fast::scaled_dot_product_attention(&q, &k, &v, 0.088, None, None))?;
    g.eval()?;
    c.eval()?;
    println!("sdpa f32 gpu vs cpu rel = {:.2e}", rel(&g, &c));
    let _ = StreamOrDevice::default();
    Ok(())
}
