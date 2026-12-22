//! Submanifold sparse 3x3x3 convolution.
//!
//! Weights use the FlexGEMM layout `[Co, 3, 3, 3, Ci]`. Half precision on the GPU
//! runs the implicit-GEMM Metal kernel ([`kernels::sparse_conv3d`]). The fallback
//! (float32, CPU, or `TRELLIS_SPCONV=gather`) gathers the 27 neighbours of every
//! active voxel into a `[M, 27 * Ci]` block and runs one GEMM against the reshaped
//! weight, in row chunks to bound memory.

use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array, Dtype};

use crate::kernels;
use crate::sparse::{profile, SparseTensor};
use crate::weights::Weights;
use crate::Result;

/// Bytes allowed for one gathered chunk.
const CHUNK_BYTES: usize = 384 << 20;

pub struct SparseConv3d {
    /// `[27 * Ci, Co]`.
    weight: Array,
    bias: Option<Array>,
    pub in_channels: i32,
    pub out_channels: i32,
    dtype: Dtype,
}

impl SparseConv3d {
    pub fn load(w: &Weights, dtype: Dtype) -> Result<Self> {
        let weight = w.get_as("weight", dtype)?;
        let s = weight.shape().to_vec();
        anyhow::ensure!(s.len() == 5 && s[1] == 3 && s[2] == 3 && s[3] == 3, "unexpected sparse conv weight shape {s:?}");
        let (co, ci) = (s[0], s[4]);
        let weight = weight.reshape(&[co, 27 * ci])?.t().contiguous()?;
        Ok(Self { weight, bias: w.opt_as("bias", dtype)?, in_channels: ci, out_channels: co, dtype })
    }

    fn implicit(&self) -> bool {
        let gather = std::env::var("TRELLIS_SPCONV").is_ok_and(|v| v == "gather");
        self.dtype != Dtype::Float32 && kernels::enabled() && !gather
    }

    pub fn forward(&self, x: &SparseTensor) -> Result<SparseTensor> {
        let n = x.len() as i32;
        let ci = self.in_channels;
        let feats = x.feats.as_dtype(self.dtype)?;
        if self.implicit() {
            let nbr = x.layout.neighbors();
            let out = profile::time(
                || format!("conv implicit r{} {}->{}", x.layout.res, ci, self.out_channels),
                || {
                    let zero;
                    let bias = match &self.bias {
                        Some(b) => b,
                        None => {
                            zero = ops::zeros_dtype(&[self.out_channels], self.dtype)?;
                            &zero
                        }
                    };
                    kernels::sparse_conv3d(&feats, nbr, &self.weight, bias)
                },
            )?;
            return Ok(x.replace(out));
        }
        let padded = ops::concatenate(&[&feats, &ops::zeros_dtype(&[1, ci], self.dtype)?], 0)?;
        let nbr = x.layout.neighbors();
        let row_bytes = 27 * ci as usize * dtype_bytes(self.dtype);
        let chunk = ((CHUNK_BYTES / row_bytes).max(1024) as i32).min(n.max(1));
        let mut outs = Vec::new();
        let mut start = 0;
        while start < n {
            let end = (start + chunk).min(n);
            let rows = end - start;
            let idx = nbr.index((start..end, ..)).reshape(&[-1])?;
            let tag = || format!("r{} {}->{}", x.layout.res, ci, self.out_channels);
            let g = profile::time(|| format!("conv gather {}", tag()), || Ok(padded.take_axis(&idx, 0)?.reshape(&[rows, 27 * ci])?))?;
            let y = profile::time(
                || format!("conv gemm {}", tag()),
                || {
                    Ok(match &self.bias {
                        Some(b) => ops::addmm(b, &g, &self.weight, 1.0, 1.0)?,
                        None => g.matmul(&self.weight)?,
                    })
                },
            )?;
            outs.push(y);
            start = end;
        }
        let out = if outs.len() == 1 { outs.pop().unwrap() } else { ops::concatenate(&outs, 0)? };
        Ok(x.replace(out))
    }
}

fn dtype_bytes(d: Dtype) -> usize {
    match d {
        Dtype::Float32 | Dtype::Int32 | Dtype::Uint32 => 4,
        Dtype::Float16 | Dtype::Bfloat16 => 2,
        _ => 8,
    }
}
