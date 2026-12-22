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
- **Characters:** sculpt soft shapes from text, paint a model from drawings, find a skeleton and make it
  walk, film it. CPU only.
- **Studio:** a native Mac window to generate, repair, animate and export, with every version kept.
- **Built for agents:** every command speaks JSON with stable error codes, and `trellis mcp` serves the
  same tools to Claude, Codex or any MCP client.

## Quick start

You need an Apple Silicon Mac (macOS 14 or newer), [Rust](https://rustup.rs) and CMake
(`brew install cmake`). No Python.

```sh
git clone https://github.com/yeheskieltame/trellis-rs && cd trellis-rs
cargo xtask setup                 # downloads MLX, builds, links ~/.local/bin/trellis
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
trellis ui              # opens the window
trellis ui chair.glb    # with a model or a photo
```

![Trellis Studio, a Mac window with a walking figure](docs/img/studio.webp)

A native Mac window, all Rust: egui for the controls, wgpu for the model. No browser, no server, no
JavaScript. Drop a photo to make a model, or drop a GLB, OBJ or STL to work on it.

- **Repair:** shows what is wrong with the mesh and offers the fix. Every version stays, with its picture.
- **Animate:** finds the skeleton, plays the walk, lets you drag through time and see the bones.
- **Export:** the files, a folder for a game, or a film as MP4.

| Drop a file | See the bones | Count the polygons |
|---|---|---|
| ![First page: drop a photo or a 3D model](docs/img/studio-welcome.jpg) | ![The skeleton drawn over the figure](docs/img/studio-skeleton.jpg) | ![The same figure with 4,994 triangles, edges shown](docs/img/studio-polygons.jpg) |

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

## A character from start to finish

<a href="examples/ranger/ranger.glb"><img src="docs/img/ranger.webp" width="360" alt="A ranger in a green jacket walks while he turns once"></a>

This ranger was made **without** an image to 3D model. Codex drew him, Claude wrote his shape as text, and
the tools here did the rest on the CPU, in about 10 seconds from the text files to the walking model.

![Codex's drawing of the front, the sculpted shape, the painted model, the walking model and his face](docs/img/ranger-steps.jpg)

```sh
sculta eval --strict --scene --out clothes.glb clothes.sculta   # clothes and boots: exact, hard surfaces
trellis sculpt head.json                                        # head, hair, hands: shapes that melt together
trellis paint paint.json -o ranger.glb                          # the drawings become colour and normal map
trellis rig ranger.glb                                          # skeleton, weights, walk and idle
trellis film ranger.rigged.glb -o ranger.mp4                    # the film
```

Files, measurements and the script are in [`examples/ranger`](examples/ranger). The same drawing through
TRELLIS.2, next to this one, is still to come.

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
| Skeleton, skin, walk cycle | trellis, with [BoneDry](https://github.com/wrong-nebula/bonedry) for animals and the idle | `trellis rig game.glb` |
| A film of it | trellis with Jolteon and ffmpeg | `trellis film game.rigged.glb -o game.mp4` |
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
