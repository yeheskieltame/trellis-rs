//! Small building blocks shared by every network.

use mlx_rs::{fast, ops, Array, Dtype};

use crate::weights::Weights;
use crate::Result;

/// A scalar with a fixed dtype, so `bf16 * scalar` stays `bf16` (MLX promotes otherwise).
pub fn scalar(v: f32, dtype: Dtype) -> Array {
    let a = Array::from_f32(v);
    if dtype == Dtype::Float32 {
        a
    } else {
        a.as_dtype(dtype).unwrap()
    }
}

/// `nn.Linear`: `y = x W^T + b`, computed in the weight's dtype.
pub struct Linear {
    pub weight_t: Array,
    pub bias: Option<Array>,
    pub dtype: Dtype,
}

impl Linear {
    pub fn load(w: &Weights, dtype: Dtype) -> Result<Self> {
        let weight = w.get_as("weight", dtype)?;
        Ok(Self { weight_t: weight.t(), bias: w.opt_as("bias", dtype)?, dtype })
    }

    pub fn in_features(&self) -> i32 {
        self.weight_t.dim(0)
    }

    pub fn out_features(&self) -> i32 {
        self.weight_t.dim(1)
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let x = if x.dtype() == self.dtype { x.clone() } else { x.as_dtype(self.dtype)? };
        let shape = x.shape().to_vec();
        let x2 = if shape.len() == 2 { x } else { x.reshape(&[-1, shape[shape.len() - 1]])? };
        let y = match &self.bias {
            Some(b) => ops::addmm(b, &x2, &self.weight_t, 1.0, 1.0)?,
            None => x2.matmul(&self.weight_t)?,
        };
        if shape.len() == 2 {
            Ok(y)
        } else {
            let mut out = shape.clone();
            *out.last_mut().unwrap() = self.out_features();
            Ok(y.reshape(&out)?)
        }
    }
}

/// `LayerNorm32`: normalise in float32, then cast back to the input dtype.
pub struct LayerNorm {
    pub weight: Option<Array>,
    pub bias: Option<Array>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn plain(eps: f32) -> Self {
        Self { weight: None, bias: None, eps }
    }

    pub fn load(w: &Weights, eps: f32) -> Result<Self> {
        Ok(Self { weight: w.opt_as("weight", Dtype::Float32)?, bias: w.opt_as("bias", Dtype::Float32)?, eps })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let xf = if dt == Dtype::Float32 { x.clone() } else { x.as_dtype(Dtype::Float32)? };
        let y = fast::layer_norm(&xf, self.weight.as_ref(), self.bias.as_ref(), self.eps)?;
        Ok(if dt == Dtype::Float32 { y } else { y.as_dtype(dt)? })
    }
}

pub fn silu(x: &Array) -> Result<Array> {
    Ok(mlx_rs::nn::silu(x)?)
}

/// `nn.GELU(approximate="tanh")`, evaluated in float32 like PyTorch's opmath.
pub fn gelu_tanh(x: &Array) -> Result<Array> {
    let dt = x.dtype();
    let xf = x.as_dtype(Dtype::Float32)?;
    let y = mlx_rs::nn::gelu_approximate(&xf)?;
    Ok(if dt == Dtype::Float32 { y } else { y.as_dtype(dt)? })
}

/// Sinusoidal timestep embedding (`TimestepEmbedder.timestep_embedding`).
pub fn timestep_embedding(t: &[f32], dim: usize) -> Array {
    let half = dim / 2;
    let mut data = Vec::with_capacity(t.len() * dim);
    for &tv in t {
        let freqs = (0..half).map(|i| (-(10000f32.ln()) * i as f32 / half as f32).exp());
        let args: Vec<f32> = freqs.map(|f| tv * f).collect();
        data.extend(args.iter().map(|a| a.cos()));
        data.extend(args.iter().map(|a| a.sin()));
        if dim % 2 == 1 {
            data.push(0.0);
        }
    }
    Array::from_slice(&data, &[t.len() as i32, dim as i32])
}
