# Spec: TRELLIS.2 image conditioning (DINOv3 ViT-L/16)

Implementation-ready reference for porting the TRELLIS.2 image encoder to Rust (mlx-rs).
Every fact below was read from the sources listed in the last section. Nothing was run.

## 1. What TRELLIS.2 does (`DinoV3FeatureExtractor`)

Source: `reference/TRELLIS.2/trellis2/modules/image_feature_extractor.py`, lines 59-118.
Model: `facebook/dinov3-vitl16-pretrain-lvd1689m` (from `pipeline.json` → `image_cond_model`).

### 1.1 Input image (before the extractor)

`Trellis2ImageTo3DPipeline.preprocess_image` (`pipelines/trellis2_image_to_3d.py`, lines 127-162) gives the extractor an RGB `PIL.Image`:

1. If the largest side is over 1024 px, downscale with `Image.LANCZOS` so that the largest side is 1024: `scale = min(1, 1024/max_size)`, new size `(int(w*scale), int(h*scale))`.
2. Get alpha. Use the image's own alpha if it is RGBA and not fully opaque. Otherwise run BiRefNet (`briaai/RMBG-2.0`) to produce RGBA.
3. bbox = the min/max x and y of pixels where `alpha > 0.8*255` (`np.argwhere` on [row, col], then reordered to x0,y0,x1,y1).
4. `center = ((x0+x1)/2, (y0+y1)/2)` (float). `size = max(x1-x0, y1-y0)` (int). Crop box is `(cx - size//2, cy - size//2, cx + size//2, cy + size//2)`. The box can be fractional or outside the image. Pillow rounds the box coordinates, and the area outside the image is filled with zeros.
5. Convert to float and premultiply: `rgb = rgb/255 * alpha/255`, then `(x*255).astype(uint8)` (truncation, not rounding). The result is an RGB image on a black background. It is square up to ±1 px, because the box side is `2*(size//2)`.

### 1.2 Extractor `__call__` (per resolution)

`get_cond(image, resolution)` sets `image_cond_model.image_size = resolution` and then calls the extractor:

```
img = img.resize((S, S), Image.LANCZOS)              # S = 512 or 1024 (PIL, uint8 RGB)
x   = np.asarray(img.convert('RGB'), f32) / 255       # [S,S,3]
x   = x.permute(2,0,1)                                # [3,S,S], batched -> [B,3,S,S]
x   = (x - mean) / std                                # mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
h   = model.embeddings(x, bool_masked_pos=None)       # [B, 1+4+N, 1024]
pe  = model.rope_embeddings(x)                        # (cos, sin) each [N, 64]
for layer in model.layer: h = layer(h, position_embeddings=pe)
out = F.layer_norm(h, (1024,))                        # NO weight/bias, eps = 1e-5 (torch default)
return out                                            # [B, 5+N, 1024]
```

Key points:

* **The model's own final `norm` (`norm.weight`/`norm.bias`) is not used.** TRELLIS.2 applies a parameter-free LayerNorm with eps 1e-5 to the last layer's output. trellis2mlx confirmed this the hard way: applying the learned final norm gives an empty occupancy grid (0 voxels).
* **All tokens are returned.** That is CLS (index 0), then 4 registers (1..4), then the patches in row-major order (h outer, w inner). Nothing is dropped.
* Output shapes:
  * S=512 → 32×32 = 1024 patches → **cond `[B, 1029, 1024]`**
  * S=1024 → 64×64 = 4096 patches → **cond `[B, 4101, 1024]`**
* Which resolution feeds which stage (`run`, lines 539-590):
  * `cond_512` feeds the sparse-structure flow, plus the 512 shape and tex flows (pipeline `512`), plus the LR stage of the cascade.
  * `cond_1024` (computed unless `pipeline_type == '512'`) feeds the 1024 shape/tex flows.
* Negative (CFG) conditioning: `neg_cond = torch.zeros_like(cond)`, with the same shape, all zeros.
* The flow models cast `cond` to their dtype (bf16) and use it only as cross-attention K/V (`cross_attn.to_kv`: Linear 1024→3072).
* Dtype: the DINOv3 checkpoint is F32, `from_pretrained` loads it as F32, and TRELLIS.2 does not cast it. The whole encoder runs in fp32.
* Version note: the TRELLIS code accesses `model.rope_embeddings` and `model.layer`, which matches transformers **4.56/4.57** (`DINOv3ViTRopePositionEmbedding`). On transformers `main` these were renamed to `rotary_emb` and `model.layer` (encoder submodule). The math is identical, and the checkpoint keys are unchanged (`layer.{i}.*`).

### 1.3 Pillow LANCZOS (needed for bit-level parity)

Use the Rust `image` crate's Lanczos3 only if you can accept small differences. To match Pillow (`Image.resize(..., LANCZOS)` on a uint8 RGB image):

* The filter is Lanczos with support a = 3, `sinc(x)*sinc(x/3)` for |x|<3. On downscale the support is stretched by `scale = in/out` (antialias), so the effective support is `3*scale` and the kernel argument is `(j - center + 0.5) / scale`.
* Weights per output pixel are computed in double and normalized to sum 1. For 8-bit images they are converted to fixed point with `PRECISION_BITS = 32 - 8 - 2 = 22`, rounding with an initial `1 << (PRECISION_BITS-1)`.
* Two separable passes, **horizontal first, then vertical**. The intermediate image is **uint8** (clipped to 0..255 after each pass).
* The pixel center is `center = (i + 0.5) * scale`, and the window is `[max(0, int(center - support + 0.5)), min(in, int(center + support + 0.5)))`.

The 1024 conditioning usually upsamples a ≤1024 crop. The 512 conditioning usually downsamples.

## 2. DINOv3 ViT-L/16 hyperparameters

`config.json` (identical in the `camenduru/` and `onnx-community/` mirrors and on ModelScope; the official repo is gated):

| field | value |
|---|---|
| hidden_size | 1024 |
| num_hidden_layers | 24 |
| num_attention_heads | 16 (head_dim = 64) |
| intermediate_size | 4096 |
| hidden_act | `gelu` (exact erf GELU, not tanh) |
| use_gated_mlp | false (plain MLP, not SwiGLU) |
| patch_size | 16 |
| num_channels | 3 |
| num_register_tokens | 4 |
| image_size | 224 (only used for the RoPE module's defaults; RoPE is recomputed from the real input size) |
| rope_theta | **100.0** (trellis2mlx's docstring says 10000, but its code uses 100, which is correct) |
| layer_norm_eps | 1e-5 (norm1, norm2, final norm) |
| layerscale_value | 1.0 (init only; real values are in the checkpoint) |
| query_bias / key_bias / value_bias / proj_bias | true / **false** / true / true |
| mlp_bias | true |
| pos_embed_shift / jitter / rescale | null / null / 2.0. All three are training-only (`if self.training`). **Inference uses no augmentation.** |
| drop_path_rate, attention_dropout | 0.0 |
| torch_dtype | float32 |

The preprocessor config uses the same ImageNet mean/std. TRELLIS does its own resize, not the HF processor.

## 3. Forward pass (inference, `eval()`)

Notation: B batch, S image side, n = S/16, N = n², T = 5 + N, D = 1024, H = 16, hd = 64.

### 3.1 Embeddings
```
p   = Conv2d(3→1024, k=16, s=16, bias=True)(x)        # [B,1024,n,n]
p   = p.flatten(2).transpose(1,2)                     # [B,N,1024], index = row*n + col
tok = cat([cls_token.expand(B,1,D), register_tokens.expand(B,4,D), p], dim=1)  # [B,T,D]
```
* No absolute position embedding is added. `mask_token` is in the checkpoint but is unused at inference (`bool_masked_pos=None`).
* For MLX, transpose the patch weight from `[1024,3,16,16]` (OIHW) to `[1024,16,16,3]` (OHWI) and feed NHWC. Equivalently, reshape the image into 16×16 patches and do a single matmul with the weight reshaped to `[1024, 3*16*16]` in (c, kh, kw) order.

### 3.2 2D RoPE (computed once per input size, fp32)
```
inv_freq[k] = 1 / 100 ** (k * 4/64),  k = 0..15        # torch.arange(0, 1, 4/hd) -> 16 values: 0, 1/16, ..., 15/16
cy[i] = 2*((i + 0.5)/n) - 1,   cx[j] = 2*((j + 0.5)/n) - 1   # patch centers in [-1, 1]
coords[N,2] = meshgrid(cy, cx, indexing='ij').flatten   # row-major; coords[:,0]=y (row), coords[:,1]=x (col)
angles[N,2,16] = 2*pi * coords[:,:,None] * inv_freq[None,None,:]
angles = angles.reshape(N,32)       # [y-freqs(16) | x-freqs(16)]
angles = tile(angles, 2)            # [N,64] = [y16 | x16 | y16 | x16]
cos, sin = cos(angles), sin(angles) # computed in fp32, then cast to the pixel dtype (fp32 here)
```
* Coordinates are normalized to the image ([-1, 1] whatever the resolution). So 512 and 1024 inputs cover the same angle range with a finer grid. The periods in coordinate units are `100^(k/16)` for k = 0..15 (1 up to about 74.99).
* Apply to q and k per head ([B,H,T,64]), **only on the last N tokens**. The first `T - N = 5` tokens (CLS + registers) are not rotated:
  ```
  rotate_half(x) = cat(-x[..., 32:], x[..., :32])
  q_p = q_p*cos + rotate_half(q_p)*sin ; same for k_p
  ```
  This is the "half split" (NeoX) convention, not interleaved pairs. With the tiled layout, dim d and d+32 are rotated together by the same angle.

### 3.3 Transformer layer (×24, pre-norm)
```
r = h
h = LayerNorm(eps=1e-5, affine)(h)                       # layer.{i}.norm1
q = h @ Wq^T + bq ; k = h @ Wk^T          (NO bias) ; v = h @ Wv^T + bv
q,k,v -> [B,16,T,64]; apply RoPE to q,k (patch tokens only)
a = softmax(q k^T * 64**-0.5) v                          # full bidirectional, no mask
a = a.transpose -> [B,T,1024] @ Wo^T + bo
h = r + a * lambda1_attn                                 # layer.{i}.layer_scale1.lambda1
r = h
h = LayerNorm(eps=1e-5, affine)(h)                       # layer.{i}.norm2
h = down( GELU_erf( up(h) ) )                            # 1024 -> 4096 -> 1024, with biases
h = r + h * lambda1_mlp                                  # layer.{i}.layer_scale2.lambda1
```
No drop path at inference. The attention scale is 1/8.

### 3.4 Output
* TRELLIS.2: `F.layer_norm(h, [1024])` with no affine and eps 1e-5. Return `[B, T, 1024]`.
* (Plain HF `DINOv3ViTModel.forward` would apply the learned `norm.*` instead. **Do not** do that for TRELLIS.)

## 4. Checkpoint (`model.safetensors`, single file)

The header was read from the ungated mirror `camenduru/dinov3-vitl16-pretrain-lvd1689m`. File size is 1,212,559,808 bytes. It has **415 tensors, all F32**, and metadata `{"format":"pt"}`.

| key | shape | dtype |
|---|---|---|
| `embeddings.cls_token` | [1, 1, 1024] | F32 |
| `embeddings.register_tokens` | [1, 4, 1024] | F32 |
| `embeddings.mask_token` | [1, 1, 1024] | F32 (unused) |
| `embeddings.patch_embeddings.weight` | [1024, 3, 16, 16] | F32 |
| `embeddings.patch_embeddings.bias` | [1024] | F32 |
| `layer.{i}.norm1.weight` / `.bias` | [1024] | F32 |
| `layer.{i}.attention.q_proj.weight` | [1024, 1024] | F32 |
| `layer.{i}.attention.q_proj.bias` | [1024] | F32 |
| `layer.{i}.attention.k_proj.weight` | [1024, 1024] | F32 (no `k_proj.bias`) |
| `layer.{i}.attention.v_proj.weight` | [1024, 1024] | F32 |
| `layer.{i}.attention.v_proj.bias` | [1024] | F32 |
| `layer.{i}.attention.o_proj.weight` | [1024, 1024] | F32 |
| `layer.{i}.attention.o_proj.bias` | [1024] | F32 |
| `layer.{i}.layer_scale1.lambda1` | [1024] | F32 |
| `layer.{i}.norm2.weight` / `.bias` | [1024] | F32 |
| `layer.{i}.mlp.up_proj.weight` | [4096, 1024] | F32 |
| `layer.{i}.mlp.up_proj.bias` | [4096] | F32 |
| `layer.{i}.mlp.down_proj.weight` | [1024, 4096] | F32 |
| `layer.{i}.mlp.down_proj.bias` | [1024] | F32 |
| `layer.{i}.layer_scale2.lambda1` | [1024] | F32 |
| `norm.weight` / `norm.bias` | [1024] | F32 (**not used by TRELLIS**) |

i = 0..23. Count: 5 embedding + 24×17 layer + 2 final = 415. Linear weights are `[out, in]` (torch convention), so `y = x @ W^T + b`. `inv_freq` is a non-persistent buffer and is **not** in the file; compute it. trellis2mlx loads 412 arrays: everything except `mask_token` and `norm.*`.

Memory: about 303M parameters, about 1.2 GB fp32. You can cast to bf16/fp16 for speed, but parity with TRELLIS is in fp32.

## 5. Parity notes (trellis2mlx and source)

1. **Final norm.** Use the parameter-free LayerNorm with eps **1e-5**. trellis2mlx has a test (`tests/test_dinov3_source_contract.py`) that pins `mx.fast.layer_norm(x, None, None, 1e-5)` and forbids 1e-6. Using the learned `norm.weight/bias` leads to 0 sparse voxels.
2. **Return all 1029/4101 tokens**, prefix tokens included. The flow models were trained to cross-attend to all of them.
3. **RoPE skips the 5 prefix tokens.** Use theta 100 (not 10000). Use the half-split rotate_half on a 64-dim head with the `[y16|x16|y16|x16]` layout. Coordinates are patch centers in [-1, 1], y first. Training-time coordinate augmentation is off.
4. **No k bias.** q, v and o have biases.
5. **GELU is exact (erf).** The flow DiTs later use tanh-GELU. Do not mix them up.
6. Precision: upstream runs fp32 on CUDA with SDPA. Note that PyTorch on Ampere+ enables TF32 for cuDNN convs by default (`torch.backends.cudnn.allow_tf32 = True`), so the reference patch embedding may carry TF32 rounding. Matmuls are not TF32 by default. Expect max-abs differences around 1e-4..1e-3 after 24 layers. That is fine for conditioning.
7. Image resampling (PIL LANCZOS with uint8 intermediates, see §1.3) and the premultiply-with-truncation step (§1.1 step 5) are the largest sources of input mismatch. Match them before debugging the network.
8. trellis2mlx keeps the encoder in fp32 and computes cos/sin in numpy float64, then casts to fp32. Upstream computes them in fp32. The difference is negligible.

## Sources
* `reference/TRELLIS.2/trellis2/modules/image_feature_extractor.py`
* `reference/TRELLIS.2/trellis2/pipelines/trellis2_image_to_3d.py`
* `reference/trellis2mlx/trellmlx/models/dinov3.py`, `tests/test_dinov3_source_contract.py`, `docs/validation.md` (records 412 loaded arrays and features of shape (1, 1029, 1024))
* transformers `modeling_dinov3_vit.py` (main and v4.57.0) and `configuration_dinov3_vit.py`
* `config.json`, `preprocessor_config.json`, and the safetensors header from the ungated mirrors of `facebook/dinov3-vitl16-pretrain-lvd1689m`
