# trellis-rs

Turn one photo into a textured 3D model on your Mac, then clean it up for games, the web or 3D printing.
Everything runs locally, in Rust, on the Apple Silicon GPU.

![A crown made from one photo: the photo, then four views of the generated model](docs/img/crown.jpg)

It is a native port of Microsoft's [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (4B) with the
original weights. The networks match the PyTorch release to float precision (fp32 within about 1e-6),
so you get the same models without Python, CUDA or a cloud account.

- **Generate:** one image in, a PBR `.glb` out (base colour, metallic, roughness, alpha).
- **Clean up any model:** GLB, OBJ or STL, also ones made elsewhere. Repair, polygon budget, levels of
  detail, normal and occlusion maps, watertight remesh, smoothing, mirroring, scale. The texture is
  baked onto the new mesh. Seconds, CPU only.
- **Studio:** a local web page to generate, inspect, edit and compare versions. Works offline.
- **Built for agents:** every command speaks JSON with stable error codes, and `trellis mcp` serves the
  same tools to Claude, Codex or any MCP client.

## Quick start

You need an Apple Silicon Mac (macOS 14 or newer), [Rust](https://rustup.rs) and CMake
(`brew install cmake`). No Python.

```sh
git clone https://github.com/yeheskieltame/trellis-rs && cd trellis-rs
scripts/setup.sh                  # downloads MLX, builds, links ~/.local/bin/trellis
trellis setup                     # downloads the models into the Hugging Face cache (~15 GB, once)
trellis generate photo.png -o chair.glb
```

`trellis doctor` tells you what is missing. One model, DINOv3, is gated: accept its license at
[huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
and run `hf auth login` (or set `HF_TOKEN`) before `trellis setup`.

## Generate

| Pipeline | Time on an M5, 16 GB | |
|---|---|---|
| `1024_cascade` (default) | about 6 minutes | the original's default, most detail |
| `512` | about 75 seconds | drafts and iteration |

```sh
trellis generate photo.png -o chair.glb                       # default quality
trellis generate photo.png -o chair.glb --pipeline 512        # fast draft
trellis generate photo.png -o chair.glb --faces 200000 --texture-size 2048 --normal-map
```

Any background works. A transparent PNG skips background removal. Each run also writes
`chair.preview.png`, the photo next to four views of the result, so you can check it at a glance.
16 GB is enough, but close other heavy apps before the default pipeline or it starts swapping.

## Clean up and optimise

```sh
trellis inspect chair.glb                                           # what is wrong and which option fixes it
trellis pack chair.glb --size 1                                              # a folder a game can use
trellis edit chair.glb --remove-hidden --faces 20000 --normal-map --lods 2    # for games and the web
trellis edit chair.glb --remesh 256 --size 0.1 --ground -o print.stl          # watertight, for printing
trellis edit chair.glb --mirror x --smooth 5 -o chair.obj
```

`trellis pack` makes, in about 4 seconds, a 20,000 triangle model with a normal map, two levels of detail,
`UCX_` collision hulls, a beauty render and `asset.json`. The hulls need Hullyeah and the render needs
Jolteon (below); without them the rest is still made. `trellis edit --help` lists every option. These commands need neither the GPU nor the models.

## Studio

```sh
trellis ui        # http://127.0.0.1:8765
```

Drop a photo to generate a model, or drop a GLB, OBJ or STL to work on it. The page shows what is
wrong with the mesh, offers the fix, keeps every version side by side and gives you the files.
English and Bahasa Indonesia.

## How good is it

Eight real objects with a known shape were photographed (rendered), rebuilt by each model, fitted to
the real object and measured. Lower distance is better.

| Model | Mean distance | Within 1% | Within 2% |
|---|---|---|---|
| TRELLIS.2 512 (this port) | **0.95%** | **68.5%** | **86.5%** |
| Hunyuan3D 2.0, 50 steps | 1.44% | 52.6% | 75.6% |
| Hunyuan3D 2.0 turbo | 1.59% | 48.9% | 73.1% |

![Photo, real shape, TRELLIS.2 and Hunyuan3D 2.0 for four of the objects](docs/img/bench.jpg)

Left to right: the photo, the real shape, TRELLIS.2 512, Hunyuan3D 2.0. Eight objects and one seed
show a direction, not a final ranking. Method, caveats and scripts: [`bench/README.md`](bench/README.md).
Objects from Google Scanned Objects (CC BY 4.0) and Poly Haven (CC0).

## Finish the asset with the wrong-nebula tools

`trellis` makes the model and keeps its texture. Four small Rust tools from
[wrong-nebula](https://github.com/wrong-nebula) take it further, each from the command line or as an
MCP server, so an agent can drive the whole chain. `trellis doctor` shows which ones are installed.

| Step | Tool | Command |
|---|---|---|
| All of the next three in one go | trellis with Hullyeah and Jolteon | `trellis pack a.glb` |
| Lighter mesh, LODs, normal map | trellis | `trellis edit a.glb --faces 20000 --normal-map --lods 2 -o game.glb` |
| Collision hulls, physics checks | [Hullyeah](https://github.com/wrong-nebula/hullyeah) | `hullyeah eval --in game.glb -e 'decompose(max_hulls=8)' --glb hulls.glb` |
| Look at it under real light | [Jolteon](https://github.com/wrong-nebula/jolteon) | `jolteon render game.glb --mode pt --backend gpu --sheet 4view --out game.png` |
| Skeleton, skin, walk cycle | [BoneDry](https://github.com/wrong-nebula/bonedry) | a `.bd` script with `load("game.glb")`, `skeleton() \| bone(...)`, `bind_skin(...)` |
| Add modelled parts | [Sculta](https://github.com/wrong-nebula/sculta) | `load("game.glb")` in a Sculta script (200k triangles at most) |

<img src="docs/img/lion-jolteon.jpg" width="320" alt="A lion made with trellis, reduced to 20,000 triangles and path traced with Jolteon">

A lion from one photo, cut to 20,000 triangles with `trellis edit` in 2 seconds and path traced with
Jolteon. Hullyeah 0.4.0 drops textures when it writes a file; the fix is in
[hullyeah#29](https://github.com/wrong-nebula/hullyeah/pull/29). The tested details for agents are in
[`skills/trellis-3d/SKILL.md`](skills/trellis-3d/SKILL.md).

## Use it from an agent

```sh
claude mcp add trellis -- trellis mcp
trellis generate photo.png --json          # JSON lines: progress, then one result or error
```

The skill file [`skills/trellis-3d/SKILL.md`](skills/trellis-3d/SKILL.md) is the full contract: commands,
JSON fields, error codes, MCP tools and setup for Claude Code, Codex and OpenCode.

## How it is built

| Crate | What it does |
|---|---|
| `crates/trellis-core` | The networks on the GPU through [mlx-rs](https://github.com/oxideai/mlx-rs): DINOv3, BiRefNet, the flow transformers, sparse decoders, fused Metal kernels |
| `crates/trellis-mesh` | The mesh side on the CPU with rayon: extraction, remesh, simplification, UV unwrap, texture bake, cleanup, GLB writer, preview renderer. No GPU code, builds anywhere |
| `crates/trellis-cli` | The `trellis` binary: CLI, MCP server, Studio |

MLX comes prebuilt from its official release, so building needs no Metal toolchain. `parity/` holds the
scripts that compare every network with the PyTorch original. `AGENTS.md` is the map for contributors.

Not done yet: `--pipeline pixal3d` ([Pixal3D](https://github.com/TencentARC/Pixal3D), follows the photo's
camera) is ported but has not had its parity and end to end checks, so treat it as experimental.
There is no quad retopology.

## Contributing

Bug reports, results from other Macs and pull requests are welcome. Start with
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

The code is MIT, see [`LICENSE`](LICENSE). It ports and bundles work by Microsoft, Tencent, valeo.ai and
others under MIT and Apache 2.0, listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Model
weights are downloaded separately and keep their own licenses: TRELLIS.2 (MIT), DINOv3 (Meta DINOv3
License), BiRefNet (MIT).
