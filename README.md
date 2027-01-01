# trellis-rs

Turn one photo into a textured 3D model on your Mac, then clean it up for games, the web or 3D printing.
Everything runs locally, in Rust, on the Apple Silicon GPU.

![Paijo: the drawing, then three views of the 3D head made from it](docs/img/head.jpg)

*Paijo, a game hero: the drawing on the left, the 3D head on the right. Shape and hair come from `trellis generate` at `512` and
`--close`. Sharp eyes, face paint and fine strands were added with scripts that are now moving into the tool, see
[what real work taught us](bench/README.md#learned-from-real-work).*

It is a native port of Microsoft's [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (4B) with the
original weights. The networks match the PyTorch release to float precision (fp32 within about 1e-6),
so you get the same models without Python, CUDA or a cloud account.

- **Generate:** one image in, a PBR `.glb` out (base colour, metallic, roughness, alpha).
- **Carve:** a coloured model from a front and a side picture in about a second, without any AI model or download.
- **Clean up any model:** GLB, OBJ or STL, also ones made elsewhere. Repair, polygon budget, levels of
  detail, normal and occlusion maps, watertight remesh, smoothing, mirroring, scale. The texture is
  baked onto the new mesh. Seconds, CPU only.
- **Characters:** sculpt soft shapes from text, paint a model from drawings, find a skeleton and make it
  walk, film it. CPU only.
- **Studio:** a native Mac window to generate, repair, animate and export, with every version kept.
- **Built for agents:** every command speaks JSON with stable error codes, and `trellis mcp` serves the
  same tools to Claude, Codex or any MCP client.

## Quick start

You need a Mac with Apple Silicon (M1 or newer), macOS 14 or newer, 16 GB of memory and about 25 GB of
free disk. No Python. An agent can do all of this for you, see [Use it from an agent](#use-it-from-an-agent).

**1. Tools to build with** (skip what you have)

```sh
xcode-select --install                                            # Apple's compiler and git
curl --proto '=https' -sSf https://sh.rustup.rs | sh              # Rust, from rustup.rs
brew install cmake                                                # CMake, with Homebrew from brew.sh
```

**2. Build and install.** A few minutes the first time.

```sh
git clone https://github.com/yeheskieltame/trellis-rs && cd trellis-rs
cargo xtask setup
```

This downloads MLX, builds, and links `trellis` into `~/.local/bin`. If your shell does not look there yet,
it prints the one line that fixes it. Keep the folder: the command lives in it.

**3. Try it.** Repairing, sculpting, painting and playing a model need no download:

```sh
trellis ui examples/ranger/ranger.glb
```

**4. For photos, get the models** (about 15 GB, once). One of them, DINOv3 by Meta, wants your consent:

1. Sign in at Hugging Face and accept the license on
   [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
2. Make a token with read access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Log in with it, then download:

```sh
brew install hf && hf auth login
trellis setup
trellis generate photo.png -o chair.glb
```

`trellis doctor` tells you at any time what is ready and what is missing.

| Goal | Command |
|---|---|
| A window with everything in it | `trellis ui` |
| A 3D model from a photo | `trellis generate photo.png -o chair.glb` |
| A model from drawings, no AI model needed | `trellis carve front.png --right side.png --back back.png` |
| Find out what is wrong with a model | `trellis inspect chair.glb` |
| Fewer polygons, repairs | `trellis edit chair.glb --faces 20000 --normal-map` |
| Quads that follow the shape | `trellis edit chair.glb --quads 5000 --normal-map -o chair.obj` |
| A file for a 3D printer, 10 cm | `trellis edit chair.glb --remesh 256 --size 0.1 --ground -o chair.stl` |
| A folder for Unity, Unreal, Godot or Roblox | `trellis pack chair.glb` |
| Make a figure walk | `trellis rig figure.glb` |
| A film of it | `trellis film figure.rigged.glb -o figure.mp4` |

`trellis <command> --help` lists every option.

### When something goes wrong

| You see | Do this |
|---|---|
| `command not found: trellis` | Add `~/.local/bin` to your PATH: `echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc`, then open a new terminal |
| `auth_required` | Accept the DINOv3 license and log in (step 4) with the same account |
| `models_missing` | Run `trellis setup`. It continues with what is missing |
| `out_of_memory`, or it gets very slow | Close other heavy apps, or use `--pipeline 512` |
| Hulls, render, idle or film are missing | Install the [companion tools](#finish-the-asset-with-the-wrong-nebula-tools). Everything else works without them |

**Update:** `git pull && cargo xtask setup` in the folder. **Remove:** delete the folder, `~/.local/bin/trellis`,
`~/Library/Caches/trellis-ui`, and the models `TRELLIS`, `dinov3` and `BiRefNet` in `~/.cache/huggingface/hub`.

## Generate

| Pipeline | Time on an M5, 16 GB | |
|---|---|---|
| `1024_cascade` (default) | about 6 minutes | the original's default, most detail |
| `512` | about 75 seconds | drafts and iteration, and the better choice for long wild hair, on which `1024_cascade` can take far longer |

```sh
trellis generate photo.png -o chair.glb                       # default quality
trellis generate photo.png -o chair.glb --pipeline 512        # fast draft
trellis generate photo.png -o chair.glb --turbo               # about half the time
trellis generate photo.png -o chair.glb --faces 200000 --texture-size 2048 --normal-map
```

**Hair, fur, feathers: `--close 3`.** The model leaves small pits and slits between strands. This closes the ones up to about
6 cells wide (a cell is 1/512 of the model at `512`) and drops the walls inside, so the polygons go to what you see. Very fine
creases get a little shallower, so leave it out for engraved things. Also works on `trellis export`, and takes about as long.

![Paijo's hair before and after --close 3](docs/img/close.jpg)

**Faster: `--turbo`.** It swaps the two shape models for [TRELLIS.2 Turbo](https://huggingface.co/voyager-so/TRELLIS.2-Turbo)
by Voyager (MIT), which need 4 steps instead of 12, and takes 6 better steps for the texture. Get them once with
`trellis setup --turbo` (5 GB more).

| Measured on an M5, 16 GB | Original | `--turbo` |
|---|---|---|
| Boombox, `1024_cascade`, whole run | 139 s | 76 s |
| Crown with very fine detail, `1024_cascade`, whole run | 371 s | 193 s |
| Eight real objects at `512`, mean distance to the real shape | 0.95% | 0.94% |

At `512` the shapes are as good as the original's. At `1024` very fine ornament came out softer on the crown, so take the
original for the final version of such an object.

Any background works. A transparent PNG skips background removal. Each run also writes
`chair.preview.png`, the photo next to four views of the result, so you can check it at a glance.

**Memory.** `--pipeline 512 --turbo` peaks at 5.2 GB, so it runs next to other apps on a 16 GB Mac (12 GB before January 2027, with
the same result bit for bit). The default pipeline needs about 9 GB for its largest stage: close other heavy apps first, or it
starts swapping. Every change is timed on the same jobs, see [`bench/speed.jsonl`](bench/speed.jsonl).

## Carve: pictures to a model without AI

```sh
trellis carve front.png --right side.png --back back.png --height 1.8 -o ranger.glb
```

The outlines cut the shape out of a block, a balloon rounds it, and the pictures paint it. It takes about a second on the CPU and
needs no download. The mesh is closed, so `trellis rig` and `trellis pack` can take it from there.

![Three drawings carved into a model in about a second](docs/img/carve.jpg)

It wants pictures taken straight on, with a transparent or plain light background. One picture is enough for simple
things. What no outline shows, such as the hollow of a cup, stays filled; for a photo from an angle use `generate`.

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

### Quads

```sh
cargo xtask tools                                                    # once: builds the tool that lays them out
trellis edit wolf.glb --quads 5000 --normal-map -o wolf.obj
```

`--quads N` rebuilds the surface from about N four sided faces that follow the shape, which is what you want for editing,
subdividing and animating. OBJ keeps them as quads; GLB only knows triangles, so there each quad is a pair.
[Hullyeah](https://github.com/wrong-nebula/hullyeah) lays them out with several settings at once, the best layout wins, and
trellis closes gaps, straightens them on the original surface and bakes the texture. It takes 1 to 6 seconds. Animals and people
in one skin come out well (12 to 14% irregular points); figures made of many layers (20% on the example ranger) and models of
many thin parts, such as a toy bus, come out uneven and may keep a few triangles.

## Studio

```sh
trellis ui              # opens the window
trellis ui chair.glb    # with a model or a photo
```

![Trellis Studio, a Mac window with a walking figure](docs/img/studio.webp)

A native Mac window, all Rust: egui for the controls, wgpu for the model. No browser, no server, no
JavaScript. It does everything the commands do. Choose a photo and press **Make 3D model**: the model, a lighter copy, its skeleton and walk, and a
film follow one after the other, and the film plays in the window. Switch off what you do not need. If a skeleton
cannot be found (a chair has none), the film still shows the model turning. The first time, the window
downloads the models too. Or open a GLB, OBJ or STL to work on it.

- **New:** one photo with the models (High, Turbo or Fast), or front, side and back pictures without any. Drop several
  pictures at once and they sort themselves by name. It also opens `sculpt` and `paint` files, Sculta scripts and raw data.
- **Repair:** shows what is wrong with the mesh and offers the fix. Triangles or quads. Every version stays, with its picture.
- **Animate:** finds the skeleton, plays the walk, lets you drag through time and see the bones.
- **Export:** the files, a folder for a game, a film as MP4, or a picture from where you look. Film and picture need
  Jolteon, the film also ffmpeg.
- **Models and tools:** what is installed, downloads for what is not, and the line that connects Claude or Codex.

| Drop a file | Pictures to a model, no AI | See the bones |
|---|---|---|
| ![First page: drop a photo or a 3D model](docs/img/studio-welcome.jpg) | ![Front, right side and back pictures in their places](docs/img/studio-outlines.jpg) | ![The skeleton drawn over the figure](docs/img/studio-skeleton.jpg) |

English and Bahasa Indonesia.

## How good is it

Eight real objects with a known shape were photographed (rendered), rebuilt by each model, fitted to
the real object and measured. Lower distance is better.

| Model | Mean distance | Within 1% | Within 2% |
|---|---|---|---|
| TRELLIS.2 512 (this port) | **0.95%** | **68.8%** | **86.6%** |
| Hunyuan3D 2.0, 50 steps | 1.44% | 52.6% | 75.8% |
| Hunyuan3D 2.0 turbo | 1.58% | 49.0% | 73.3% |

![Photo, real shape, TRELLIS.2 and Hunyuan3D 2.0 for three of the objects](docs/img/bench.jpg)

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
MCP server, so an agent can drive the whole chain. They are optional. Each repo says how to build it; put the
program into `~/.local/bin`. The film also needs `brew install ffmpeg`. `trellis doctor --json` shows under
`companions` which ones it found.

| Step | Tool | Command |
|---|---|---|
| All of the next three in one go | trellis with Hullyeah and Jolteon | `trellis pack a.glb` |
| Lighter mesh, LODs, normal map | trellis | `trellis edit a.glb --faces 20000 --normal-map --lods 2 -o game.glb` |
| Collision hulls, physics checks | [Hullyeah](https://github.com/wrong-nebula/hullyeah) | `hullyeah eval --in game.glb -e 'decompose(max_hulls=8)' --glb hulls.glb` |
| Look at it under real light | [Jolteon](https://github.com/wrong-nebula/jolteon) | `jolteon render game.glb --mode pt --backend gpu --sheet 4view --out game.png` |
| Skeleton, skin, walk cycle | trellis, with [BoneDry](https://github.com/wrong-nebula/bonedry) for animals and the idle | `trellis rig game.glb` |
| A film of it | trellis with Jolteon and ffmpeg | `trellis film game.rigged.glb -o game.mp4` |
| Add modelled parts | [Sculta](https://github.com/wrong-nebula/sculta) | `load("game.glb")` in a Sculta script (200k triangles at most) |

Hullyeah 0.4.0 drops textures when it writes a file; the fix is in
[hullyeah#29](https://github.com/wrong-nebula/hullyeah/pull/29). The tested details for agents are in
[`skills/trellis-3d/SKILL.md`](skills/trellis-3d/SKILL.md).

## Use it from an agent

**Let the agent install it.** Paste this into Claude Code, Codex or any agent with a shell:

> Read all of https://raw.githubusercontent.com/yeheskieltame/trellis-rs/main/skills/trellis-3d/SKILL.md
> and set up trellis on this Mac for me.

**Already installed?** Give the agent the skill, the MCP server, or both. Run this in the repo folder:

```sh
# Claude Code
mkdir -p ~/.claude/skills && ln -s "$PWD/skills/trellis-3d" ~/.claude/skills/
claude mcp add --scope user trellis -- ~/.local/bin/trellis mcp

# Codex
mkdir -p ~/.codex/skills && ln -s "$PWD/skills/trellis-3d" ~/.codex/skills/
codex mcp add trellis -- ~/.local/bin/trellis mcp
```

Then ask in your own words: "Make a 3D model from photo.png, 20,000 triangles, ready for a game."

Other MCP clients: command `trellis`, argument `mcp`, with the full path if the app starts from the Dock.
Without skill or MCP an agent can run `trellis guide`, which prints the same guide. Every command takes
`--json` and has fixed error codes and exit codes.

## How it is built

| Folder | What it does |
|---|---|
| `crates/trellis-core` | The networks on the GPU through [mlx-rs](https://github.com/oxideai/mlx-rs): DINOv3, BiRefNet, the flow transformers, sparse decoders, fused Metal kernels |
| `crates/trellis-mesh` | The mesh side on the CPU with rayon: extraction, remesh, simplification, UV unwrap, texture bake, cleanup, GLB writer, preview renderer. No GPU code, builds anywhere |
| `crates/trellis-cli` | The `trellis` binary: CLI, MCP server, Studio |
| `crates/xtask` | The chores: `cargo xtask setup`, `tools`, `ranger`, `bench` |

Other folders: `examples/ranger` (a character from start to finish), `bench` (comparison with other models, speed and memory), `parity`
(checks against the original), `docs` (specs and pictures), `skills` (the agent guide), `licenses` and `vendor` (third-party).
Ignored by git: `target` (builds), `.mlx-dist` and `.tools` (needed by `trellis` when it runs), `out` (results) and
`reference` (the original code, for `parity` and `bench`).

MLX comes prebuilt from its official release, so building needs no Metal toolchain. `parity/` holds the
scripts that compare every network with the PyTorch original. `AGENTS.md` is the map for contributors.

Not done yet: `--pipeline pixal3d` ([Pixal3D](https://github.com/TencentARC/Pixal3D), follows the photo's
camera) is ported but has not had its parity and end to end checks, so treat it as experimental. Landmarks that fit a drawing onto
a face, and separate eyes and mouth, are next.

## Contributing

Bug reports, results from other Macs and pull requests are welcome. Start with
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

The code is MIT, see [`LICENSE`](LICENSE). It ports and bundles work by Microsoft, Tencent, valeo.ai and
others under MIT and Apache 2.0, listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Model
weights are downloaded separately and keep their own licenses: TRELLIS.2 (MIT), DINOv3 (Meta DINOv3
License), BiRefNet (MIT).
