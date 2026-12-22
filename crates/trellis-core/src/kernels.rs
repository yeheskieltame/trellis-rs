//! Fused Metal kernels for the flow DiT's memory-bound steps.
//!
//! Each kernel reproduces PyTorch's rounding points (float32 math, bf16 stores
//! where the original casts), so results match the unfused reference.

use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::{Array, Dtype};

use crate::Result;

/// Fused kernels run only on the GPU; `TRELLIS_UNFUSED=1` selects the plain MLX ops
/// (needed for CPU parity runs).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TRELLIS_UNFUSED").is_none())
}

thread_local! {
    static GELU: MetalKernel = MetalKernel::new(
        "trellis_gelu_tanh",
        &["inp"],
        &["out"],
        r#"
            uint i = thread_position_in_grid.x;
            float x = float(inp[i]);
            float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            out[i] = T(0.5f * x * (1.0f + metal::precise::tanh(inner)));
        "#,
        MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() },
    ).expect("gelu kernel");

    // qkv: [B*N, 3, H, D] -> q, k, v: [B, H, N, D]. q and k get per-head RMS norm
    // (normalize * gamma * sqrt(D), rounded to T) then 3D RoPE (rounded to T).
    static QKV: MetalKernel = MetalKernel::new(
        "trellis_qkv_norm_rope",
        &["qkv", "gq", "gk", "cosv", "sinv"],
        &["q", "k", "v"],
        r#"
            uint lane = thread_position_in_grid.x;      // 0..31, 4 channels each
            uint head = thread_position_in_grid.y;      // 0..H-1
            uint row = thread_position_in_grid.z;       // b * N + n
            uint b = row / N;
            uint n = row % N;
            uint src = (row * 3) * H * D + head * D;
            uint dst = ((b * H + head) * N + n) * D;
            for (uint j = 0; j < 4; ++j) {
                uint d = lane * 4 + j;
                v[dst + d] = qkv[src + 2 * H * D + d];
            }
            for (uint which = 0; which < 2; ++which) {
                uint s = src + which * H * D;
                float x[4];
                float ss = 0.0f;
                for (uint j = 0; j < 4; ++j) {
                    x[j] = float(qkv[s + lane * 4 + j]);
                    ss += x[j] * x[j];
                }
                ss = simd_sum(ss);
                float denom = max(metal::precise::sqrt(ss), 1e-12f);
                const device float* g = which == 0 ? gq : gk;
                float y[4];
                for (uint j = 0; j < 4; ++j) {
                    uint d = lane * 4 + j;
                    y[j] = float(T((x[j] / denom) * g[head * D + d] * 11.313708498984761f));
                }
                for (uint j = 0; j < 2; ++j) {
                    uint p = lane * 2 + j;
                    float c = cosv[n * (D / 2) + p];
                    float sn = sinv[n * (D / 2) + p];
                    float a = y[2 * j];
                    float bb = y[2 * j + 1];
                    float re = a * c - bb * sn;
                    float im = a * sn + bb * c;
                    device T* o = which == 0 ? q : k;
                    o[dst + 2 * p] = T(re);
                    o[dst + 2 * p + 1] = T(im);
                }
            }
        "#,
        MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() },
    ).expect("qkv kernel");

    // LayerNorm (no affine, float32) -> T, then T(T(y * T(1 + scale)) + shift).
    // One threadgroup of 256 threads per row of C channels.
    static LN_MOD: MetalKernel = MetalKernel::new(
        "trellis_layernorm_modulate",
        &["x", "scale", "shift"],
        &["out"],
        r#"
            uint row = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint b = row / N;
            const device T* xr = x + row * C;
            float s1 = 0.0f;
            for (uint i = tid; i < C; i += 256) s1 += float(xr[i]);
            threadgroup float red[8];
            s1 = simd_sum(s1);
            if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mean = 0.0f;
            for (uint i = 0; i < 8; ++i) mean += red[i];
            mean /= float(C);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s2 = 0.0f;
            for (uint i = tid; i < C; i += 256) { float d = float(xr[i]) - mean; s2 += d * d; }
            s2 = simd_sum(s2);
            if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float var = 0.0f;
            for (uint i = 0; i < 8; ++i) var += red[i];
            var /= float(C);
            float inv = metal::precise::rsqrt(var + 1e-6f);
            for (uint i = tid; i < C; i += 256) {
                T y = T((float(xr[i]) - mean) * inv);
                T one_plus = T(1.0f + float(scale[b * C + i]));
                T m = T(float(y) * float(one_plus));
                out[row * C + i] = T(float(m) + float(shift[b * C + i]));
            }
        "#,
        MetalKernelOptions { ensure_row_contiguous: true, ..Default::default() },
    ).expect("layernorm kernel");

    // Submanifold 3x3x3 sparse convolution as an implicit GEMM on the M5 neural
    // accelerators (MetalPerformancePrimitives matmul2d, float32 accumulation).
    // x: [N, CI], nbr: [N, 27] (N = missing), w: [27 * CI, CO], bias: [CO] -> out: [N, CO].
    // Each simdgroup owns an SM x SN output block and walks the 27 offsets, loading the
    // neighbour rows straight from x; offsets with no neighbour in the block are skipped.
    static SPCONV: MetalKernel = MetalKernel::new(
        "trellis_spconv_nax",
        &["x", "nbr", "w", "bias"],
        &["out"],
        r#"
            constexpr int SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
            const int n = nbr_shape[0];
            const ushort lane = thread_index_in_simdgroup;
            const ushort sg = simdgroup_index_in_threadgroup;
            const short qid = lane >> 2;
            const short fm = (qid & 4) | ((lane >> 1) & 3);
            const short fn = ((qid & 2) | (lane & 1)) * 4;
            const int row0 = int(threadgroup_position_in_grid.y) * BM + int(sg / WN) * SM;
            const int col0 = int(threadgroup_position_in_grid.x) * BN + int(sg % WN) * SN;
            if (row0 >= n) return;
            metal::vec<float, 8> acc[TM][TN];
            for (short tm = 0; tm < TM; ++tm)
                for (short tn = 0; tn < TN; ++tn) acc[tm][tn] = 0.0f;
            for (int k = 0; k < 27; ++k) {
                const device T* xs[TM][2];
                bool ok[TM][2];
                bool any = false;
                for (short tm = 0; tm < TM; ++tm) {
                    for (short i = 0; i < 2; ++i) {
                        int m = row0 + tm * 16 + fm + 8 * i;
                        int j = m < n ? nbr[size_t(m) * 27 + k] : n;
                        ok[tm][i] = j < n;
                        xs[tm][i] = x + size_t(j < n ? j : 0) * CI + fn;
                        any |= j < n;
                    }
                }
                if (!simd_any(any)) continue;
                const device T* wk = w + size_t(k) * CI * CO + col0 + fn;
                for (int c = 0; c < CI; c += 16 * TK) {
                    metal::vec<T, 8> a[TM][TK];
                    metal::vec<T, 8> b[TK][TN];
                    for (short tk = 0; tk < TK; ++tk) {
                        for (short tm = 0; tm < TM; ++tm) {
                            for (short i = 0; i < 2; ++i) {
                                metal::vec<T, 4> v;
                                if (PROBE == 1) v = metal::vec<T, 4>(T(c + i));
                                else v = *(const device metal::vec<T, 4>*)(xs[tm][i] + c + 16 * tk);
                                v = ok[tm][i] ? v : metal::vec<T, 4>(0);
                                for (short j = 0; j < 4; ++j) a[tm][tk][4 * i + j] = v[j];
                            }
                        }
                        for (short tn = 0; tn < TN; ++tn) {
                            for (short i = 0; i < 2; ++i) {
                                metal::vec<T, 4> v;
                                if (PROBE == 2) v = metal::vec<T, 4>(T(c - i));
                                else v = *(const device metal::vec<T, 4>*)(wk + size_t(c + 16 * tk + fm + 8 * i) * CO + tn * 16);
                                for (short j = 0; j < 4; ++j) b[tk][tn][4 * i + j] = v[j];
                            }
                        }
                    }
                    for (short tk = 0; tk < TK; ++tk)
                        for (short tm = 0; tm < TM; ++tm)
                            for (short tn = 0; tn < TN; tn += 2)
                                spconv_mma<T>(acc[tm][tn], acc[tm][tn + 1], a[tm][tk], b[tk][tn], b[tk][tn + 1]);
                }
            }
            for (short tm = 0; tm < TM; ++tm) {
                for (short i = 0; i < 2; ++i) {
                    int m = row0 + tm * 16 + fm + 8 * i;
                    if (m >= n) continue;
                    for (short tn = 0; tn < TN; ++tn) {
                        int col = col0 + tn * 16 + fn;
                        metal::vec<T, 4> v;
                        for (short j = 0; j < 4; ++j) v[j] = T(acc[tm][tn][4 * i + j] + float(bias[col + j]));
                        *(device metal::vec<T, 4>*)(out + size_t(m) * CO + col) = v;
                    }
                }
            }
        "#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            header: r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <typename T>
METAL_FUNC void spconv_mma(
    thread metal::vec<float, 8>& c0,
    thread metal::vec<float, 8>& c1,
    thread const metal::vec<T, 8>& a,
    thread const metal::vec<T, 8>& b0,
    thread const metal::vec<T, 8>& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto cb = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  for (short i = 0; i < 8; i++) {
    ca[i] = a[i];
    cb[i] = b0[i];
    cb[8 + i] = b1[i];
    cc[i] = c0[i];
    cc[8 + i] = c1[i];
  }
  op.run(ca, cb, cc);
  for (short i = 0; i < 8; i++) {
    c0[i] = cc[i];
    c1[i] = cc[8 + i];
  }
}
"#
            .into(),
            ..Default::default()
        },
    ).expect("sparse conv kernel");
}

fn dtype_arg(d: Dtype) -> (String, TemplateArg) {
    ("T".to_string(), TemplateArg::Dtype(d))
}

/// `GELU(approximate="tanh")` with float32 math, stored in the input dtype.
pub fn gelu_tanh(x: &Array) -> Result<Array> {
    let n = x.size() as i32;
    let out = GELU.with(|k| unsafe {
        k.apply(
            &[x],
            &[MetalKernelOutput { shape: x.shape().to_vec(), dtype: x.dtype() }],
            (n, 1, 1),
            (256, 1, 1),
            MetalKernelApplyOptions { template_args: vec![dtype_arg(x.dtype())], ..Default::default() },
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

/// Splits fused `qkv` (`[B, N, 3*H*D]`), applies per-head RMS norm and 3D RoPE to
/// q and k, and returns q, k, v as `[B, H, N, D]`.
pub fn qkv_norm_rope(qkv: &Array, heads: i32, gamma_q: &Array, gamma_k: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array, Array)> {
    let (b, n) = (qkv.dim(0), qkv.dim(1));
    let d = qkv.dim(2) / 3 / heads;
    anyhow::ensure!(d == 128, "fused qkv kernel expects head_dim 128, got {d}");
    let qkv = qkv.reshape(&[b * n, 3, heads, d])?;
    let shape = vec![b, heads, n, d];
    let dt = qkv.dtype();
    let out = QKV.with(|k| unsafe {
        k.apply(
            &[&qkv, gamma_q, gamma_k, cos, sin],
            &[
                MetalKernelOutput { shape: shape.clone(), dtype: dt },
                MetalKernelOutput { shape: shape.clone(), dtype: dt },
                MetalKernelOutput { shape, dtype: dt },
            ],
            (32, heads, b * n),
            (32, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![
                    dtype_arg(dt),
                    ("N".into(), TemplateArg::Int(n)),
                    ("H".into(), TemplateArg::Int(heads)),
                    ("D".into(), TemplateArg::Int(d)),
                ],
                ..Default::default()
            },
        )
    })?;
    let mut it = out.into_iter();
    Ok((it.next().unwrap(), it.next().unwrap(), it.next().unwrap()))
}

/// `LayerNorm(x, 1e-6) * (1 + scale) + shift` for `x: [B, N, C]`, `scale`/`shift: [B, 1, C]`.
pub fn layernorm_modulate(x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    let (b, n, c) = (x.dim(0), x.dim(1), x.dim(2));
    let dt = x.dtype();
    let scale = scale.as_dtype(dt)?;
    let shift = shift.as_dtype(dt)?;
    let out = LN_MOD.with(|k| unsafe {
        k.apply(
            &[x, &scale, &shift],
            &[MetalKernelOutput { shape: vec![b, n, c], dtype: dt }],
            (256 * b * n, 1, 1),
            (256, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![dtype_arg(dt), ("N".into(), TemplateArg::Int(n)), ("C".into(), TemplateArg::Int(c))],
                ..Default::default()
            },
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}

/// Tile shape of [`sparse_conv3d`]: `(BM, BN, WM, WN, TK)`, overridable with
/// `TRELLIS_SPCONV_TILE=bm,bn,wm,wn,tk` for tuning.
fn spconv_tile(co: i32) -> (i32, i32, i32, i32, i32) {
    if let Ok(v) = std::env::var("TRELLIS_SPCONV_TILE") {
        let p: Vec<i32> = v.split(',').map(|s| s.parse().unwrap()).collect();
        return (p[0], p[1].min(co), p[2], p[3], p[4]);
    }
    if co >= 128 {
        (128, 128, 4, 4, 2)
    } else {
        (128, co, 4, co / 32, 2)
    }
}

/// Submanifold sparse convolution: `out[i] = bias + sum_k x[nbr[i, k]] @ w[k]` with
/// `x: [N, CI]`, `nbr: [N, 27]` int32 (`N` = missing), `w: [27 * CI, CO]` (contiguous),
/// `bias: [CO]`. Accumulates in float32 and rounds once to the input dtype.
pub fn sparse_conv3d(x: &Array, nbr: &Array, w: &Array, bias: &Array) -> Result<Array> {
    let (n, ci) = (x.dim(0), x.dim(1));
    let co = w.dim(1);
    anyhow::ensure!(ci % 16 == 0 && co % 32 == 0, "sparse conv kernel needs CI % 16 == 0 and CO % 32 == 0, got {ci} -> {co}");
    let dt = x.dtype();
    let (bm, bn, wm, wn, tk) = spconv_tile(co);
    let out = SPCONV.with(|k| unsafe {
        k.apply(
            &[x, nbr, w, bias],
            &[MetalKernelOutput { shape: vec![n, co], dtype: dt }],
            ((co / bn) * 32 * wm * wn, (n + bm - 1) / bm, 1),
            (32 * wm * wn, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![
                    dtype_arg(dt),
                    ("CI".into(), TemplateArg::Int(ci)),
                    ("CO".into(), TemplateArg::Int(co)),
                    ("BM".into(), TemplateArg::Int(bm)),
                    ("BN".into(), TemplateArg::Int(bn)),
                    ("WM".into(), TemplateArg::Int(wm)),
                    ("WN".into(), TemplateArg::Int(wn)),
                    ("TK".into(), TemplateArg::Int(tk)),
                    ("PROBE".into(), TemplateArg::Int(std::env::var("TRELLIS_SPCONV_PROBE").map(|v| v.parse().unwrap()).unwrap_or(0))),
                ],
                ..Default::default()
            },
        )
    })?;
    Ok(out.into_iter().next().unwrap())
}
