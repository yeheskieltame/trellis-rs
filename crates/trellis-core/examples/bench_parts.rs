//! Times the pieces of one DiT block at a given token count (batch 2, bf16).

use std::time::Instant;

use mlx_rs::{fast, random, Array, Dtype};
use trellis_core::nn::gelu_tanh;
use trellis_core::rope::Rope3d;

fn time(label: &str, iters: usize, mut f: impl FnMut() -> Array) {
    f().eval().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        f().eval().unwrap();
    }
    println!("{label:>28}: {:8.2} ms", t.elapsed().as_secs_f64() * 1000.0 / iters as f64);
}

fn main() -> anyhow::Result<()> {
    trellis_core::init();
    let n: i32 = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(12000);
    let (b, c, h, d) = (2, 1536, 12, 128);
    let bf = Dtype::Bfloat16;
    let x = random::normal::<f32>(&[b, n, c][..], None, None, None)?.as_dtype(bf)?;
    let w_qkv = random::normal::<f32>(&[c, 3 * c][..], None, None, None)?.as_dtype(bf)?;
    let w_o = random::normal::<f32>(&[c, c][..], None, None, None)?.as_dtype(bf)?;
    let w1 = random::normal::<f32>(&[c, 8192][..], None, None, None)?.as_dtype(bf)?;
    let w2 = random::normal::<f32>(&[8192, c][..], None, None, None)?.as_dtype(bf)?;
    let q = random::normal::<f32>(&[b, h, n, d][..], None, None, None)?.as_dtype(bf)?;
    let kc = random::normal::<f32>(&[b, h, 1029, d][..], None, None, None)?.as_dtype(bf)?;
    let hid = random::normal::<f32>(&[b, n, 8192][..], None, None, None)?.as_dtype(bf)?;
    let q4 = random::normal::<f32>(&[b, n, h, d][..], None, None, None)?.as_dtype(bf)?;
    let coords: Vec<[i32; 3]> = (0..n).map(|i| [i / 1024 % 32, i / 32 % 32, i % 32]).collect();
    let rope = Rope3d::new(&coords, 128, (1.0, 10000.0));
    let it = 5;
    time("qkv matmul", it, || x.matmul(&w_qkv).unwrap());
    time("out proj matmul", it, || x.matmul(&w_o).unwrap());
    time("mlp1 matmul", it, || x.matmul(&w1).unwrap());
    time("mlp2 matmul", it, || hid.matmul(&w2).unwrap());
    time("self sdpa", it, || fast::scaled_dot_product_attention(&q, &q, &q, 0.088, None, None).unwrap());
    time("cross sdpa", it, || fast::scaled_dot_product_attention(&q, &kc, &kc, 0.088, None, None).unwrap());
    time("gelu (f32 roundtrip)", it, || gelu_tanh(&hid).unwrap());
    time("gelu (bf16)", it, || mlx_rs::nn::gelu_approximate(&hid).unwrap());
    time("layernorm f32 roundtrip", it, || {
        fast::layer_norm(x.as_dtype(Dtype::Float32).unwrap(), None, None, 1e-6).unwrap().as_dtype(bf).unwrap()
    });
    time("rope (f32, split/stack)", it, || rope.apply(&q4).unwrap());
    time("rms norm f32", it, || fast::rms_norm(q4.as_dtype(Dtype::Float32).unwrap(), None, 1e-24).unwrap().as_dtype(bf).unwrap());
    time("transpose copy q", it, || q4.transpose_axes(&[0, 2, 1, 3]).unwrap() * 1.0f32);
    Ok(())
}
