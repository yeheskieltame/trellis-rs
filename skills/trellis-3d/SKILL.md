---
name: trellis-3d
description: Turn one image of an object into a textured PBR 3D model (.glb) locally on this Mac with TRELLIS.2, and clean up or optimise any GLB, OBJ or STL (`trellis` CLI or `trellis mcp`). Use when asked to make a 3D model, 3D asset, GLB or mesh from a picture, photo, render or product shot, or to inspect, repair, reduce polygons, bake normal maps, make LODs, remesh, make watertight for 3D printing, smooth, mirror, resize, convert, preview or re-export a 3D model, or to build a model or character from drawings without an AI model, texture a model from pictures, rig, animate or film one.
---

# trellis: image to 3D on Apple Silicon

`trellis` runs Microsoft TRELLIS.2 (4B) natively on the Mac GPU. One image in, one textured
PBR `.glb` out (base colour, metallic, roughness, alpha), plus a preview PNG you can look at.
Same weights and same results as the original PyTorch release.

## Which command

| The user wants | Do |
|---|---|
| a 3D model from a photo or picture | `generate`, look at the preview, then `pack` or `edit` if it is for a game or for printing |
| a model from drawings or pictures straight from the front and side, or no models and no GPU | `carve`: about a second, no AI model |
| a model for a game engine | `pack model.glb` |
| a walking figure for a game | `edit --faces 15000 --normal-map`, then `rig`, then `pack` the rigged file: the walk is in `<name>.animated.glb` |
| to know what is wrong with a model | `inspect`, then `edit` with the options it advises |
| fewer polygons | `edit --faces N --normal-map` |
| quads, clean topology, retopology | `edit --quads 5000 --normal-map -o x.obj` |
| LODs, another size or format | `edit` |
| to print it | `edit --remesh 256 --ground --size 0.1 -o print.stl` for 10 cm, check `after.watertight` and `after.parts` |
| a figure that walks | `inspect` says whether it already does (`skeleton`, `clips`). If not: `rig`. Repair with `edit` first, never after (it drops the skeleton) |
| a video, or a studio picture (`-o x.png`) | `rig`, then `film` |
| a character without `generate` | `sculpt` and Sculta for the shape, `paint`, `rig`, `film` |
| to work by hand | tell them to run `trellis ui` |

Only `generate` needs the 15 GB of models and the GPU. Everything else runs right after the install.
Read the last JSON line, and look at the preview picture before you say it is done. When a detail matters (hems,
cuffs, hands), look closer: `trellis preview model.glb --size 1100`.

## Install, when `trellis` is not there

Check `command -v trellis` and `~/.local/bin/trellis` first. Needs an Apple Silicon Mac, macOS 14 or newer,
16 GB of memory and about 25 GB of free disk. Ask the user where to put the folder: it has to stay there.

```sh
xcode-select -p; cargo --version; cmake --version     # missing: xcode-select --install, rustup.rs, brew install cmake
git clone https://github.com/yeheskieltame/trellis-rs && cd trellis-rs
cargo xtask setup                                     # a few minutes: run it in the background
~/.local/bin/trellis inspect examples/ranger/ranger.glb --json      # proof that it works, no models needed
```

If `~/.local/bin` is not on the PATH, call it by its full path and offer to add it to `~/.zshrc`. Ask before you
install Rust, CMake or Homebrew, and before the 15 GB download below. To update: `git pull && cargo xtask setup`.

## Before the first `generate`

```sh
trellis doctor --json      # "ready": which pipelines can run; "files": what is missing
trellis setup --json       # downloads missing models (~15 GB once) into the Hugging Face cache; `--progress-file` as below
```

`auth_required` from setup means the DINOv3 license was not accepted. A human must open
https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m, accept, and run `hf auth login`
(or set `HF_TOKEN`). Ask the user; you cannot do this for them.

## Generate

```sh
trellis generate photo.jpg -o out/chair.glb --json
```

- Input: PNG/JPEG/WebP of a single object. Any background works; a transparent PNG skips
  background removal and gives the cleanest cut-out.
- `--pipeline 1024_cascade` (default, the original's default, most detail): about 6 minutes on
  an M5 16 GB. `--pipeline 512`: about 75 s, less fine detail. Use 512 for drafts and iteration,
  and for long wild hair, on which 1024 takes more than 15 minutes.
- Memory: `512 --turbo` peaks at about 5 GB, `1024_cascade` needs about 9 GB for its largest stage.
- `--turbo`: about half the time (measured 139 s to 76 s, and 371 s to 193 s, at `1024_cascade`; about 40 s at `512`). Needs `trellis setup
  --turbo` once (5 GB); `ready` in `doctor` then says `512_turbo` and `1024_cascade_turbo`. As good as the original at `512`; very
  fine ornament at `1024` gets softer, so leave it out for the final version of such an object. Not for `pixal3d`.
- Time depends on object complexity (more surface = more tokens). The GPU is fully busy; run one
  job at a time.
- `--seed N` gives a different but reproducible result. `--faces 200000 --texture-size 2048`
  for lighter files (defaults 1M faces, 4096 textures; a default GLB is ~80-110 MB).
- Triangles that can never be seen from outside are removed, so the budget goes to the visible
  surface. `--keep-hidden` keeps them, as the original does.
- `--close 3` closes pits and slits between strands of hair, fur and feathers (1 to 8 cells, closes up to about twice that
  width) and drops the walls inside. Fine creases get shallower: not for engraving. For `generate` and `export`.
- `--normal-map` bakes the detail lost in simplification; worth it below about 200k faces. `--ao`
  bakes ambient occlusion.
- `--save-raw out/chair.trlvox` keeps the decoder output, so `trellis export` can re-export with
  other face or texture settings in ~25 s without rerunning inference.

### Long runs and agent shell timeouts

A 6 minute run exceeds most tool-call timeouts. Run it in the background and read the progress
file, which always holds the latest event as one JSON object:

```sh
trellis generate photo.jpg -o out/chair.glb --progress-file out/chair.progress.json --json > out/chair.log 2>&1 &
cat out/chair.progress.json   # {"type":"progress","stage":"shape 1024","step":5,"steps":12,"percent":41.3,"elapsed_s":151.2}
```

When finished, the progress file holds the final `{"type":"result",...}` or `{"type":"error",...}`.

## Output (`--json`)

stdout carries JSON lines: progress events, then exactly one final line.

```json
{"type":"result","ok":true,"glb":"/abs/out/chair.glb","preview":"/abs/out/chair.preview.png",
 "glb_bytes":88659340,"mesh":{"vertices":1005072,"faces":930911,"texture_size":4096},
 "voxels":7448633,"resolution":1024,"params":{...},"timings_s":{"inference":337.8,"export":33.7,"total":371.5}}
```

Always look at `preview` (input image + 4 views) to check the result before reporting success.

## Clean up and optimise any model

Works on GLB, OBJ and STL, also ones not made here. CPU only, seconds, no models needed.

```sh
trellis inspect chair.glb --json     # triangles, holes, hidden faces, watertight, UVs, and "advice"
trellis pack chair.glb -o chair_game --size 1 --json   # everything for a game in one folder, about 4 s
trellis edit chair.glb -o game.glb --remove-hidden --faces 20000 --normal-map --lods 2 --json
trellis edit chair.glb -o print.stl --remesh 256 --size 0.1 --ground --json
```

Start with `inspect`: each line of `advice` names the option that fixes it. Cleanup (weld, broken
and duplicate faces, dust, winding) always runs unless `--no-clean`.

| option | effect |
|---|---|
| `--faces N` | at most N triangles; the look is baked onto the new mesh |
| `--quads N` | rebuild from about N quads (100 to 20000) that follow the shape, for editing, subdividing, animating; not with `--faces`. Write `-o x.obj` to keep them as quads, GLB holds pairs of triangles. A surface that is not closed is remeshed first. Needs `cargo xtask tools` once in the repository folder. `files[].quads` says how it went: `quads`, `irregular` (0.12 is good, 0.3 uneven), `skewed`, `open_edges` |
| `--normal-map`, `--ao` | bake surface detail, ambient occlusion |
| `--remove-hidden` | drop triangles never visible from outside. Opens the surface: not for printing, and not for a figure that will move |
| `--lods N` | N more files `_lod1`, `_lod2`..., each half the triangles and half the texture size |
| `--fill-holes 0.1` | close holes up to this share of the model's size |
| `--remesh 64..1024` | rebuild as one closed, watertight skin; use for printing and broken meshes |
| `--keep-parts N`, `--min-part S` | keep the N largest separate parts (counted after a remesh); drop parts below this share of the surface |
| `--smooth N`, `--mirror x` | smoothing passes; copy one half onto the other (`-x` keeps the other side) |
| `--size M`, `--ground` | longest side in metres; origin at the centre of the base |
| `-o x.stl` | written for slicers: millimetres, Z up (and read that way). GLB and OBJ are metres, Y up |
| `--texture-size N`, `--smooth-angle D` | texture pixels; shade edges sharper than D degrees hard |

Animations, skins and morph targets are not kept; the result lists them under `not_supported`.
`pack` works on the resting shape too, always removes hidden triangles, and puts the untouched moving file next to it
(role `animated`). Its result holds `folder`, `manifest` (`asset.json`), `files` (each with a `role`: `model`, `lod`,
`animated`, `collision`, `render`, `preview`) and `skipped`. The render runs on the CPU.
The edit result holds `output`, `files` (with LODs), `before`, `after` (check `after.watertight`
for printing), `steps` and `preview`.

## From pictures without an AI model: carve

```sh
trellis carve front.png --right side.png --back back.png --height 1.8 -o ranger.glb --json   # about 1 s, CPU
trellis carve sign.png --depth 0.1 --square 1 -o sign.glb --json                             # one picture
```

The outlines cut the shape, the pictures paint it; the result is one closed mesh, ready for `rig` and `pack`. The result
holds `output`, `faces`, `seen` (share of the surface a picture shows) and `preview`.

- Pictures: transparent, or a plain light background with room around the object; straight on (a photo from an angle gives a
  skewed shape); the whole object standing on the same ground in each. Drawings with parallel projection are best.
- `--right`: a figure looks to the right in this picture. `--left`: to the left. One side is enough. Without `--back` the
  front shows through on the back.
- One picture gives a shape as deep as its outline is round. `--depth` sets the depth as a share of the width.
- `--square 0..1`: 0 rounds between the outlines (people, animals, pots), 1 keeps it a box (crates, signs, books).
- It cannot know what no outline shows: hollows stay filled, a face is only as deep as its profile. For close-ups use `sculpt`
  for the head, for a photo from an angle `generate`.

## Characters: sculpt, paint, rig, film

CPU only, seconds each (film: about 0.7 s per frame). A complete example with all files is
`examples/ranger` in the repository. Works for a model from `trellis generate` too: start at `rig`.

```sh
trellis sculpt head.json -o head.glb --json          # parts, "watertight" per part
trellis paint paint.json -o ranger.glb --json        # "seen": share of the surface a picture shows
trellis rig ranger.glb -o ranger.rigged.glb --json   # "bones", "clips" (with "travel"), "notes", "skipped"
trellis film ranger.rigged.glb -o ranger.mp4 --clip walk --seconds 6.8 --json
```

**From nothing to a character:** the quick way is `carve` from a front and a side drawing, good for figures seen from some
distance. For close-ups draw front, side and back with parallel projection (an A-pose, plain light grey
background, the same height in all of them), plus the head up close. Measure widths and depths in the drawings. Model hard things
(clothes, belts, boots) with Sculta lofts from those numbers and soft ones with `sculpt`. Paint, look, fix, repeat.

`sculpt` input: metres, Z up, the figure faces -Y (as Sculta). The GLB is Y up.

```json
{"parts": [{"name": "head", "color": [0.55, 0.27, 0.16], "roughness": 0.5, "cell": 0.0012, "faces": 26000, "shapes": [
  {"ball": [0, 0.01, 1.716], "size": [0.066, 0.094, 0.082]},
  {"path": [[0, -0.079, 1.704, 0.006], [0, -0.0985, 1.6645, 0.009]], "blend": 0.011},
  {"ball": [0.03, -0.084, 1.6975], "size": [0.0165, 0.0135, 0.0095], "mirror": true, "cut": true, "blend": 0.013},
  {"locks": {"center": [0, 0.013, 1.718], "size": [0.0735, 0.102, 0.086], "list": [[30, 28, 40, 44, 0.015, 0.12]]}, "blend": 0.0015}
]}]}
```

- One of `ball` (centre; `size` = radii, `turn` = degrees around X, Y, Z), `path` (`[x, y, z, radius]` points, smoothed; `flat:
  [share, x, y, z]` squeezes it) or `locks` (hair: `[around, down, turn, reach, radius, lift]`, degrees, on an ellipsoid).
- `blend` is the width of the soft seam to what stands before it (default 0, a hard crease), `cut` takes away, `mirror` adds the copy at -x (two eyes are one entry). Order matters.
- All `parts` end up in one file, each with its own colour.
- `cell` is the smallest detail, `faces` the triangle budget. The part's name becomes its material name, which `paint` uses.

`paint` input: paths are relative to the JSON file.

```json
{"models": ["body.glb", "head.glb"],
 "sets": [{"name": "outfit", "texture": 4096}, {"name": "head", "texture": 2048, "materials": ["head", "eyes", "hair"]}],
 "views": [{"image": "front.jpg", "turn": 0, "scale": 0.0012239, "origin": [512, 1502]},
           {"image": "side.jpg", "turn": -90, "scale": 0.0010757, "origin": [430, 1724], "mirror": true},
           {"image": "head_front.jpg", "turn": 0, "scale": 0.000234, "origin": [630, 7792], "weight": 150, "only": ["head", "eyes", "hair"], "trust": ["eyes", "head"]}]}
```

- `turn`: 0 sees the front, 90 the figure's left side, 180 the back. A side view that looks to the right in the picture is -90.
- `scale` is metres per pixel, `origin` the pixel where the model's origin (ground, middle) lands; it may lie outside the picture.
- A colour that does not fit its material is ignored, so a pouch does not print on the jacket behind it. `trust` turns that off
  where one material has many colours (eyes, a face with brows).
- Optional: `smooth_angle` (40), `relief` (1; strength of the normal map made from the pictures, 0 for none).

`rig`: a model without a skeleton (it refuses one that has bones), an upright figure, two or four legs apart from each other, arms away from the body. A long coat or skirt that hides the crotch puts the
hips too low; check the preview. `travel` is how many metres to move the figure per loop. Without BoneDry the walk of people still
works; the idle and the trot of animals are listed in `skipped`.

`film`: `--clip`, `--from` and `--sweep` (degrees), `--zoom 4 --look 0.9` for a face, `.mp4` or `.gif`, or `.png` for one picture (the start of the clip, turned by `--from`). Needs Jolteon, and ffmpeg unless it is a picture.

## Polish with Hullyeah, Jolteon, BoneDry and Sculta

`trellis` makes the asset and keeps its texture. Four Rust tools from https://github.com/wrong-nebula (each also an MCP server)
do the rest. `trellis doctor --json` lists them under `companions` (path and version, `null` when not installed).
Checked on 2026-12-22 with a TRELLIS.2 lion (300k triangles, 2048 texture):

| Step | Tool | What works today |
|---|---|---|
| All of it for a game | `trellis pack a.glb -o folder` | Model with normal map, `_lod1`, `_lod2`, `.collision.glb` (only the `UCX_` hulls, same place and size as the model), `.render.png`, `.preview.png`, `asset.json`. Takes the options of `edit` plus `--hulls N` and `--no-render`. Read `skipped` in the result: a missing tool is not an error |
| Fewer triangles, LODs, holes, normal map | `trellis edit` | Keeps the texture. `--faces 20000 --normal-map` takes 2 s |
| Collision hulls, physics, mesh checks | `hullyeah eval --in a.glb -e 'decompose(max_hulls=8)' --glb b.glb` | Hulls (`UCX_*`) and LOD nodes are right. **0.4.0 drops the textures on every step** (UVs stay); only `bake_maps(res=1024)` writes them again, darker and with 43% UV use. Fixed in [PR #29](https://github.com/wrong-nebula/hullyeah/pull/29), not released yet |
| Look at it | `jolteon render a.glb --mode pt --backend gpu --sheet 4view --out a.png` | Reads our textures and Y up correctly, 0.1 to 0.4 s |
| Skeleton and walk cycle | `trellis rig a.glb` | Finds the skeleton from the shape and keeps the textures. BoneDry alone drops them, and its skin weights leak between legs that stand close |
| Add modelled parts | `sculta` with `load("a.glb")` | Refuses more than 200k triangles: run `trellis edit --faces 150000` first |

All agree on the mesh: after welding, `hullyeah inspect` and `trellis inspect` report the same open and non-manifold edges.

## Errors

Final line `{"type":"error","ok":false,"error":{"code","message","hint"}}`, and the exit code:

| exit | code | meaning / what to do |
|---|---|---|
| 2 | `usage` | bad flags; see `trellis --help` |
| 3 | `models_missing` | run `trellis setup`, or what `hint` says |
| 3 | `auth_required` | a human must accept the DINOv3 license and log in (see above) |
| 4 | `invalid_input` | the image or file is missing or unreadable |
| 5 | `out_of_memory` | close other GPU-heavy apps, or use `--pipeline 512` |
| 1 | `internal` | report the message to the user |

## Other commands

- `trellis guide` prints this file.
- `trellis preview model.glb --reference photo.png` renders any model to a PNG contact sheet;
  `--wireframe` shows the polygons.
- `trellis ui [file]` opens Trellis Studio, a Mac window for people: from a photo to a rigged model and a film in one go, plus model download, repair and export. It blocks until the window is closed, so do not start it to do work yourself.
- `trellis export raw.trlvox -o model.glb --faces 300000 --texture-size 2048` re-exports.

## MCP

`trellis mcp` serves the same features over the Model Context Protocol (stdio). Tools:
`read_guide` (this file), `check_setup`, `download_models`, `generate_3d` (returns a job id), `get_job` (waits up to 55 s
per call, returns the preview image when done), `list_jobs`, `export_glb`, `preview_glb`,
`inspect_model`, `pack_model` (the whole finish for a game, as `trellis pack`), `rig_model`, `film_model`, `carve_model` (pictures to model without an AI model), `sculpt_model`, `paint_model`, `edit_model` (same options as `trellis edit`, with underscores; waits for the
result by default).

- Claude Code: `claude mcp add --scope user trellis -- ~/.local/bin/trellis mcp`
- Codex: `codex mcp add trellis -- ~/.local/bin/trellis mcp`
- OpenCode (`opencode.json`): `"mcp": { "trellis": { "type": "local", "command": ["trellis", "mcp"] } }`

Apps started from the Dock do not know `~/.local/bin`: give them the full path of `trellis`.
Pass absolute paths to MCP tools; the server's working directory may differ from yours.
