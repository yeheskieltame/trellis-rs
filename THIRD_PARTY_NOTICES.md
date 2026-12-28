# Third-party code, weights and data

This project ports or bundles work by others. Their license texts are in `licenses/`.

| What | Where here | From | License |
|---|---|---|---|
| TRELLIS.2 networks, sampler, mesh post-processing (ported to Rust) | `crates/trellis-core`, `crates/trellis-mesh` | [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2), Microsoft Corporation | MIT, `licenses/TRELLIS.2-MIT.txt` |
| Mesh simplification, hole filling, UV chart clustering (ported) | `crates/trellis-mesh/src/{simplify,holes}.rs`, `crates/trellis-mesh/src/uv/charts.rs` | [JeffreyXiang/CuMesh](https://github.com/JeffreyXiang/CuMesh), Jianfeng Xiang | MIT, `licenses/CuMesh-MIT.txt` |
| Sparse convolution layout (ported) | `crates/trellis-core/src/spconv.rs` | [JeffreyXiang/FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM), Jianfeng Xiang | MIT, `licenses/FlexGEMM-MIT.txt` |
| Pixal3D pipeline (ported) | `crates/trellis-core/src/pixal.rs` | [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D), Tencent | MIT, `licenses/Pixal3D-MIT.txt`, `licenses/Pixal3D-NOTICE.txt` |
| NAF upsampler (ported) and its released weights, converted to safetensors | `crates/trellis-core/src/naf.rs`, `crates/trellis-core/src/naf.safetensors` | [valeoai/NAF](https://github.com/valeoai/NAF), valeo.ai | Apache 2.0, `licenses/NAF-Apache-2.0.txt`. Changed: rewritten in Rust and computed only at the pixels that are read |
| mlx-sys, patched to link a prebuilt MLX | `vendor/mlx-sys` | [oxideai/mlx-rs](https://github.com/oxideai/mlx-rs), the mlx-rs authors | MIT or Apache 2.0 |
| MLX (downloaded by `cargo xtask setup`, not stored here) | `.mlx-dist/` | [ml-explore/mlx](https://github.com/ml-explore/mlx), Apple | MIT |

Model weights are downloaded by `trellis setup` and keep their own licenses: TRELLIS.2 (MIT),
DINOv3 (Meta DINOv3 License, gated on Hugging Face), BiRefNet (MIT), Pixal3D (MIT),
[TRELLIS.2 Turbo](https://huggingface.co/voyager-so/TRELLIS.2-Turbo) by Voyager (MIT; its 1024 shape stage is
[SMD-TRELLIS.2](https://huggingface.co/zjwfufu/SMD-TRELLIS.2) by Zhang et al., MIT).

Also read while porting, thanks to their authors: [trellis2mlx](https://github.com/lyonsno/trellis2mlx) (MIT)
and [trellis-mac](https://github.com/shivampkumar/trellis-mac) (MIT).

`bench/` runs [Hunyuan3D 2.0](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) for comparison only.
Its license does not apply in the EU, UK and South Korea; nothing of it is included here.
The benchmark objects come from Google Scanned Objects (CC BY 4.0) and Poly Haven (CC0) and are
not stored here.
