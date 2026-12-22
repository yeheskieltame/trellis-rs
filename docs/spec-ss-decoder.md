# Spec: Sparse Structure decoder (+ TRELLIS.2 flow/decoder weight inventory)

Implementation-ready reference for porting to Rust (mlx-rs). Everything was read from the sources and from safetensors JSON headers. No model was run.

---

## Part 1. `ss_dec_conv3d_16l8_fp16` (SparseStructureDecoder)

Checkpoint: `microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.{json,safetensors}`. TRELLIS.2's `pipeline.json` points at this TRELLIS v1 repo. As of writing it is **not in the local HF cache**. Its header was read over HTTP (range request).

Code: `reference/TRELLIS.2/trellis2/models/sparse_structure_vae.py` (`SparseStructureDecoder`, `ResBlock3d`, `UpsampleBlock3d`), `modules/norm.py`, `modules/spatial.py`, `modules/utils.py`.

### 1.1 Config
```json
{ "name": "SparseStructureDecoder",
  "args": { "out_channels": 1, "latent_channels": 8, "num_res_blocks": 2,
            "num_res_blocks_middle": 2, "channels": [512, 128, 32], "use_fp16": true } }
```
`norm_type` is not given, so it takes the default **`"layer"`**, which means `ChannelLayerNorm32` (not GroupNorm).

### 1.2 Building blocks

* **Conv3d**: kernel 3, padding 1, stride 1, with bias. Torch layout is NCDHW. The three spatial axes are tensor dims 2, 3, 4. The pipeline later calls them x, y, z.
* **ChannelLayerNorm32(C)**: `nn.LayerNorm(C)`. That means **eps = 1e-5** (torch default; trellis2mlx wrongly uses 1e-6), elementwise affine, normalized over the **channel** axis per voxel. It permutes to channels-last, casts the input to **fp32**, normalizes and applies weight/bias in fp32, then **casts back to the input dtype** (fp16 inside the torso).
* **ResBlock3d(C)** (in = out = C, so `skip_connection` is Identity and has no weights):
  ```
  h = conv1(silu(norm1(x)))
  h = conv2(silu(norm2(h)))
  return h + x
  ```
* **UpsampleBlock3d(Cin, Cout)**, mode "conv":
  ```
  y = Conv3d(Cin -> Cout*8, k3, p1)(x)     # key: blocks.{k}.conv
  return pixel_shuffle_3d(y, 2)
  ```
  `pixel_shuffle_3d` with B, C, H, W, D = x.shape and C_ = C/8:
  ```
  x.reshape(B, C_, 2, 2, 2, H, W, D).permute(0,1,5,2,6,3,7,4).reshape(B, C_, 2H, 2W, 2D)
  ```
  Index form: `out[b, c, 2h+i, 2w+j, 2d+k] = in[b, c*8 + i*4 + j*2 + k, h, w, d]`.
  In channels-last (MLX), the same is `reshape(B,H,W,D,C_,2,2,2).transpose(0,1,5,2,6,3,7,4).reshape(B,2H,2W,2D,C_)`. This matches trellis2mlx.

### 1.3 Layer list (input `[1,8,16,16,16]` → output `[1,1,64,64,64]`)

| # | module (key prefix) | op | out shape (NCDHW) | weight dtype in file |
|---|---|---|---|---|
| 0 | `input_layer` | Conv3d 8→512 | [1,512,16³] | F32 |
| – | | cast h → **fp16** | | |
| 1 | `middle_block.0` | ResBlock3d(512) | [1,512,16³] | conv F16, norm F32 |
| 2 | `middle_block.1` | ResBlock3d(512) | [1,512,16³] | |
| 3 | `blocks.0` | ResBlock3d(512) | [1,512,16³] | |
| 4 | `blocks.1` | ResBlock3d(512) | [1,512,16³] | |
| 5 | `blocks.2` | Upsample: Conv3d 512→1024, shuffle | [1,128,32³] | F16 |
| 6 | `blocks.3` | ResBlock3d(128) | [1,128,32³] | |
| 7 | `blocks.4` | ResBlock3d(128) | [1,128,32³] | |
| 8 | `blocks.5` | Upsample: Conv3d 128→256, shuffle | [1,32,64³] | F16 |
| 9 | `blocks.6` | ResBlock3d(32) | [1,32,64³] | |
| 10 | `blocks.7` | ResBlock3d(32) | [1,32,64³] | |
| – | | cast h → **fp32** (input dtype) | | |
| 11 | `out_layer.0` | ChannelLayerNorm32(32) | [1,32,64³] | F32 |
| 12 | `out_layer.1` | SiLU (no params) | | |
| 13 | `out_layer.2` | Conv3d 32→1 | **[1,1,64,64,64]** logits | F32 |

Order of execution: `input_layer → middle_block (both) → blocks[0..7] → out_layer`. The middle block comes **first** in the decoder.

Precision as run upstream (`use_fp16`): `convert_to_fp16` halves only Conv/Linear weights inside `blocks` and `middle_block`. The LayerNorm params stay F32, and so do `input_layer` and `out_layer`. Activations in the torso are fp16: convs, SiLU and the residual add run in fp16, and norms compute in fp32 and output fp16. The input `z_s` from the flow sampler is fp32. trellis2mlx runs the whole decoder in fp32 and gets usable occupancy. The pipeline thresholds at 0, so fp32 everywhere is an acceptable and safer choice.

### 1.4 Safetensors keys (75 tensors, 147,591,972 bytes, header 6552 bytes)

```
input_layer.weight                [512, 8, 3, 3, 3]   F32
input_layer.bias                  [512]               F32
middle_block.{0,1}.norm1.weight   [512]               F32   (.bias same)
middle_block.{0,1}.conv1.weight   [512, 512, 3, 3, 3] F16   (.bias [512] F16)
middle_block.{0,1}.norm2.weight   [512]               F32   (.bias same)
middle_block.{0,1}.conv2.weight   [512, 512, 3, 3, 3] F16   (.bias [512] F16)
blocks.{0,1}.norm1/norm2.{weight,bias}   [512]               F32
blocks.{0,1}.conv1/conv2.weight          [512, 512, 3, 3, 3] F16   (.bias [512] F16)
blocks.2.conv.weight              [1024, 512, 3, 3, 3] F16  (.bias [1024] F16)
blocks.{3,4}.norm1/norm2.{weight,bias}   [128]               F32
blocks.{3,4}.conv1/conv2.weight          [128, 128, 3, 3, 3] F16   (.bias [128] F16)
blocks.5.conv.weight              [256, 128, 3, 3, 3]  F16  (.bias [256] F16)
blocks.{6,7}.norm1/norm2.{weight,bias}   [32]                F32
blocks.{6,7}.conv1/conv2.weight          [32, 32, 3, 3, 3]   F16   (.bias [32] F16)
out_layer.0.weight / .bias        [32]                F32
out_layer.2.weight                [1, 32, 3, 3, 3]    F32
out_layer.2.bias                  [1]                 F32
```
Conv weights are torch `[Cout, Cin, kD, kH, kW]`. For `mx.conv3d` (NDHWC input), transpose to `[Cout, kD, kH, kW, Cin]` with `permute(0,2,3,4,1)`. Linear-style biases need no change.

### 1.5 From logits to coords (`sample_sparse_structure`, `trellis2_image_to_3d.py` lines 188-235)

```
z_s     = flow sampler output                     # [B, 8, 16, 16, 16]  (noise ~ randn(B,8,16,16,16))
decoded = decoder(z_s) > 0                        # bool [B,1,64,64,64]
ss_res  = {'512': 32, '1024': 64, '1024_cascade': 32, '1536_cascade': 32}[pipeline_type]
if ss_res != 64:
    ratio   = 64 // ss_res                        # = 2
    decoded = max_pool3d(decoded.float(), kernel=2, stride=2, pad=0) > 0.5   # = "any voxel in the 2x2x2 block"
coords  = argwhere(decoded)[:, [0, 2, 3, 4]].int()   # [N, 4] int32 = (batch, x, y, z)
```
* `argwhere` returns indices in **row-major (C) order**: sorted lexicographically by (b, c=0, x, y, z), with z changing fastest. The channel column is dropped. The SLat flow models' token order follows this ordering, so keep it (it affects RoPE only through the coords, but it matters for bit-level comparison of intermediate tensors).
* x, y, z are tensor dims 2, 3, 4 of the NCDHW volume.
* In channels-last MLX with a `[64,64,64]` bool grid `g`, the any-pool is `g.reshape(32,2,32,2,32,2).any(axis=(1,3,5))`. Coords are the nonzero indices in C order, with a batch column of 0 prepended (same as trellis2mlx `generate.py` lines 2931-2943).
* Default pipeline `1024_cascade` → ss_res 32. The coords are LR coords at 32³ for the 512 shape flow. The cascade later upsamples them: `hr_coords` → `((hr_coords[:,1:] + 0.5) / lr_resolution * (hr_resolution // 16)).int()` (lines 327-339).

Sampler for this stage (`pipeline.json`): `FlowEulerGuidanceIntervalSampler`, sigma_min 1e-5, steps 12, guidance_strength 7.5, guidance_rescale 0.7, guidance_interval [0.6, 1.0], rescale_t 5.0. Conditioning is `cond_512` `[B,1029,1024]`, and neg = zeros.

---

## Part 2. TRELLIS.2-4B flow and decoder weights (header inventory)

The files were still downloading (`blobs/*.incomplete`), but each header is complete. Headers were read as 8-byte LE u64 length followed by JSON. Blobs were identified by `input_layer` / `output_layer` shapes and the config JSONs:

| model (ckpt name) | blob prefix | tensors | dtype | total bytes |
|---|---|---|---|---|
| `ss_flow_img_dit_1_3B_64_bf16` (SparseStructureFlowModel) | `ca01377c…` | 640 | BF16 | 2,584,426,920 |
| `slat_flow_img2shape_dit_1_3B_512_bf16` (SLatFlowModel) | `ec5e0917…` | 640 | BF16 | 2,584,574,424 |
| `slat_flow_imgshape2tex_dit_1_3B_512_bf16` (SLatFlowModel) | `8371aa1c…` | 640 | BF16 | 2,584,672,728 |
| `shape_dec_next_dc_f16c32_fp16` (FlexiDualGridVaeDecoder) | `e3b718d3…` | 292 | F16 | 948,490,494 |
| `tex_dec_next_dc_f16c32_fp16` (SparseUnetVaeDecoder) | `97ea69ad…` | 284 | F16 | 948,458,812 |

The `*_1024_bf16` flows (listed in `pipeline.json`) are not in the cache yet.

Snippet used (header only, never loads tensors):
```python
import json, struct
with open(path, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(n))
```

### 2.1 Flow DiTs (all three have the same layout)

Configs: model_channels 1536, cond_channels 1024, num_blocks 30, num_heads 12 (head dim 128), mlp_ratio 5.3334 (hidden = int(1536*5.3334) = 8192), `pe_mode: rope` (no `pos_emb` tensor; RoPE is computed), `share_mod: true`, `qk_rms_norm(_cross): true`, dtype bf16. Resolution: ss_flow 16 (dense 16³ = 4096 tokens), SLat flows 32 (sparse tokens).

| key | shape | notes |
|---|---|---|
| `input_layer.weight` | [1536, Cin] | Cin = **8** (ss), **32** (shape), **64** (tex: noise 32 ‖ normalized shape SLat 32, concatenated on the feature dim as `sparse_cat([x, concat_cond])`) |
| `input_layer.bias` | [1536] | |
| `t_embedder.mlp.0.weight` / `.bias` | [1536, 256] / [1536] | sinusoidal freq dim 256 → Linear → SiLU → Linear |
| `t_embedder.mlp.2.weight` / `.bias` | [1536, 1536] / [1536] | |
| `adaLN_modulation.1.weight` / `.bias` | [9216, 1536] / [9216] | shared modulation (SiLU → Linear), 9216 = 6×1536 |
| `blocks.{i}.modulation` | [9216] | per-block additive offset (share_mod): `(modulation + mod).chunk(6)` → shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp |
| `blocks.{i}.self_attn.to_qkv.weight` / `.bias` | [4608, 1536] / [4608] | fused qkv |
| `blocks.{i}.self_attn.q_rms_norm.gamma` | [12, 128] | per-head RMSNorm gain |
| `blocks.{i}.self_attn.k_rms_norm.gamma` | [12, 128] | |
| `blocks.{i}.self_attn.to_out.weight` / `.bias` | [1536, 1536] / [1536] | |
| `blocks.{i}.norm2.weight` / `.bias` | [1536] | the only affine LN (pre-cross-attn). norm1/norm3 are non-affine, eps 1e-6 |
| `blocks.{i}.cross_attn.to_q.weight` / `.bias` | [1536, 1536] / [1536] | |
| `blocks.{i}.cross_attn.to_kv.weight` / `.bias` | [3072, 1024] / [3072] | K/V from DINOv3 cond (1024-d) |
| `blocks.{i}.cross_attn.q_rms_norm.gamma` / `k_rms_norm.gamma` | [12, 128] | |
| `blocks.{i}.cross_attn.to_out.weight` / `.bias` | [1536, 1536] / [1536] | |
| `blocks.{i}.mlp.mlp.0.weight` / `.bias` | [8192, 1536] / [8192] | GELU(**tanh** approx) |
| `blocks.{i}.mlp.mlp.2.weight` / `.bias` | [1536, 8192] / [1536] | |
| `out_layer.weight` / `.bias` | [Cout, 1536] / [Cout] | Cout = 8 (ss), 32 (shape), 32 (tex) |

i = 0..29. Count: 10 top-level (input 2, t_embedder 4, adaLN 2, out 2) + 30 blocks × 21 = 640. All three flows have exactly this key set. The ss_flow has no extra keys (no pos_emb).

### 2.2 SLat VAE decoders (sparse ConvNeXt U-Net)

Configs: `model_channels [1024,512,256,128,64]`, `latent_channels 32`, `num_blocks [4,16,8,4,0]`, block type `SparseConvNeXtBlock3d`, up block `SparseResBlockC2S3d` (channel-to-space ×2). Shape dec: `FlexiDualGridVaeDecoder`, resolution 256, out 7, predicts subdivision masks. Tex dec: `SparseUnetVaeDecoder`, out 6 (base_color 3, metallic 1, roughness 1, alpha 1), `pred_subdiv: false`.

**Sparse conv weights are stored `[Cout, kD, kH, kW, Cin]`** (flex_gemm layout, see `modules/sparse/conv/conv_flex_gemm.py:33`). That is already MLX's conv layout.

Stage s (channels C_s = 1024, 512, 256, 128), with j = 0..num_blocks[s]-1 ConvNeXt blocks, then one up block at j = num_blocks[s]:

| key | shape |
|---|---|
| `from_latent.weight` / `.bias` | [1024, 32] / [1024] |
| `blocks.{s}.{j}.conv.weight` / `.bias` | [C, 3, 3, 3, C] / [C] (full, not depth-wise, 3×3×3 sparse conv C→C) |
| `blocks.{s}.{j}.norm.weight` / `.bias` | [C] (LayerNorm) |
| `blocks.{s}.{j}.mlp.0.weight` / `.bias` | [4C, C] / [4C] |
| `blocks.{s}.{j}.mlp.2.weight` / `.bias` | [C, 4C] / [C] |
| `blocks.{s}.{n_s}.norm1.weight` / `.bias` | [C] |
| `blocks.{s}.{n_s}.conv1.weight` / `.bias` | [8·C/2, 3, 3, 3, C] / [8·C/2] (= [4C, …]; see table below) |
| `blocks.{s}.{n_s}.conv2.weight` / `.bias` | [C/2, 3, 3, 3, C/2] / [C/2] |
| `blocks.{s}.{n_s}.to_subdiv.weight` / `.bias` | [8, C] / [8] (**shape dec only**) |
| `output_layer.weight` / `.bias` | [7, 64] / [7] (shape) · [6, 64] / [6] (tex) |

Concrete up-block (`C2S`) shapes. conv1 outputs `8 × C_next` so that channel-to-space ×2 yields C_next:

| stage s | n_s (ConvNeXt blocks) | C → C_next | `blocks.s.n_s.conv1.weight` | `conv2.weight` |
|---|---|---|---|---|
| 0 | 4 | 1024 → 512 | [4096, 3, 3, 3, 1024] | [512, 3, 3, 3, 512] |
| 1 | 16 | 512 → 256 | [2048, 3, 3, 3, 512] | [256, 3, 3, 3, 256] |
| 2 | 8 | 256 → 128 | [1024, 3, 3, 3, 256] | [128, 3, 3, 3, 128] |
| 3 | 4 | 128 → 64 | [512, 3, 3, 3, 128] | [64, 3, 3, 3, 64] |

Stage 4 (64 ch) has 0 blocks. After the last up block, `output_layer` (Linear 64 → 7 or 6) is applied. Tensor counts: shape dec 292 = tex dec 284 + 4 × `to_subdiv` (weight+bias). There are no skip-connection convs in either file.

(Exact ConvNeXt and C2S forward semantics, such as the order of norm, conv and MLP, and how `to_subdiv` gates the upsampled voxels, are in `trellis2/models/sc_vaes/` and `modules/sparse/`. They are not covered here.)
