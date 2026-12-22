//! TRELLIS.2 inference on Apple Silicon.
//!
//! Every network runs on the GPU through MLX. Custom Metal kernels cover the
//! operations MLX does not ship (sparse submanifold convolution).

pub mod birefnet;
pub mod dinov3;
pub mod flow;
pub mod hub;
pub mod imageops;
pub mod kernels;
pub mod models;
pub mod naf;
pub mod nn;
pub mod pipeline;
pub mod pixal;
pub mod rope;
pub mod sampler;
pub mod slat_decoder;
pub mod sparse;
pub mod spconv;
pub mod ss_decoder;
pub mod weights;

pub use mlx_rs::{Array, Dtype};

pub type Result<T> = anyhow::Result<T>;

/// Must run before the first MLX operation. MLX computes float32 matmuls in TF32
/// on the GPU by default (about 1e-3 relative error); the original runs DINOv3 and
/// the flow embedders in full float32, so TF32 is off unless the user sets it.
pub fn init() {
    if std::env::var_os("MLX_ENABLE_TF32").is_none() {
        std::env::set_var("MLX_ENABLE_TF32", "0");
    }
}
