# Working on this repo (for coding agents)

Native Rust port of Microsoft TRELLIS.2 (image to textured 3D) for Apple Silicon. To *use* the
tool, read `skills/trellis-3d/SKILL.md` (also `trellis guide` and the MCP tool `read_guide`; one text, keep it current). This file is for changing the code.

## Layout

- `crates/trellis-core`: neural networks on the GPU through `mlx-rs` (MLX 0.32.2, its official
  prebuilt release unpacked in `.mlx-dist` by `cargo xtask setup`, linked through the patched `vendor/mlx-sys`; never edit vendor/).
  `pipeline.rs` orchestrates (`512` and `1024_cascade`), `flow.rs` is the DiT shared by all three
  flows, `kernels.rs` holds fused Metal kernels, `slat_decoder.rs`/`spconv.rs`/`sparse.rs` the sparse
  decoders, `sampler.rs` Euler as the original and second order steps for `turbo`, `dinov3.rs` the image encoder, `pixal.rs`/`naf.rs` the Pixal3D pipeline (`--pipeline pixal3d`), `imageops.rs` Pillow-exact resizes, `models.rs` the list
  of model files, `hub.rs` the Hugging Face cache lookup.
- `crates/trellis-mesh`: CPU mesh side (rayon): dual-grid extraction, hole filling, BVH, remesh,
  QEM simplification, UV unwrap (`uv/`: chart clustering, ARAP flattening, bitmap packing), texture bake + Telea inpaint, GLB
  writer, software preview renderer. Spec: `docs/spec-mesh-postprocess.md`.
  Beyond the original: `edit.rs` (the `edit` and `inspect` pipelines), `model.rs` (GLB/OBJ/STL
  loader), `asset.rs` (writers), `clean.rs` (weld, winding, parts, watertight repair, smooth,
  mirror, report), `hidden.rs` (faces never seen from outside), `transfer.rs` (bakes colour, normal
  and occlusion maps from one mesh to another), `sculpt.rs` (soft shapes from JSON, surface nets), `paint.rs` (projects
  pictures onto a model), `quads.rs` (closes, straightens and judges quad layouts), `carve.rs` (outlines in pictures to a model: a Poisson balloon, then `sculpt`'s surface and `paint`), `rig/` (`solid` filled voxels, `skeleton` from the shape, `skin` weights along the inside,
  `motion` the walk and BoneDry clips, `write` puts them into a GLB and freezes poses).
- `crates/trellis-cli`: the `trellis` binary. `run.rs` (jobs shared by CLI and MCP), `mcp.rs`
  (stdio MCP server), `setup.rs` (downloads, doctor), `errors.rs` (stable error codes), `pack.rs` (`trellis pack`: calls Hullyeah and Jolteon), `rig.rs` (`trellis rig` and `film`), `quads.rs` (asks Hullyeah for quad layouts, picks the best), `studio/`
  (Trellis Studio, the window: `mod.rs` state, jobs and pages, `photo.rs` the page that makes a model, `system.rs` models and tools, `viewer.rs` the wgpu renderer with its WGSL,
  `widgets.rs` colours and controls, `lang.rs` English to Indonesian; egui and wgpu, no web page).
- `crates/xtask`: the chores (`cargo xtask setup`, `tools`, `ranger`, `bench`). No shell scripts in this repo: add chores here.
- `examples/ranger`: a whole character without an image to 3D model; `cargo xtask ranger` rebuilds it and is the end to end check of
  `sculpt`, `paint`, `rig` and `film`.
- `bench/`: compares image to 3D models on real objects with known shape (`bench/README.md`). Its Python runs the
  other models (Hunyuan3D, `reference/.venv-hunyuan`); scoring is `examples/compare_shape.rs`, pictures are Jolteon.
- `parity/`: Python not needed to build or run: PyTorch golden-output scripts (`reference/.venv`, original code in `reference/`);
  matching Rust checks are `crates/trellis-core/examples/parity_*.rs`.

## Rules

- Every change to a network must keep parity with the original. Run the relevant
  `parity/ref_*.py` and `examples/parity_*` pair; fp32 results agree to ~1e-6 relative today.
- The raw decoder mesh winds its faces by axis, not by side: never trust its normals
  (`transfer::Source::new(.., oriented: false)`).
- `simplify_with(.., optimal: false)` must stay bit-exact with CuMesh (test `simplify_matches_reference`); speed work goes
  into `optimal: true`. After changes there run `examples/simplify_error.rs`, after changes in `uv/` run `examples/uv_quality.rs`.
- A quad is two triangles in a row, `[a, b, c]` and `[a, c, d]`; steps that reorder or drop single faces break that
  (`quads::pairs` finds out). A new option of the CLI also gets its place in Studio and in the MCP tool.
- `clean::make_watertight` relies on every step keeping each edge balanced (walked as often one way
  as the other). Deleting single faces breaks that; collapse or flip instead.
- Call `trellis_core::init()` first in every binary or example (turns off MLX's TF32 matmuls).
- The owner wants low CPU load: build and run heavy things with `nice -n 10`, keep PyTorch at
  2 threads, and say before a long GPU run how long it will take.
- mlx-rs: ops between bf16/f16 arrays and f32 scalars promote to f32 (use `nn::scalar`);
  `use mlx_rs::ops::indexing::IndexOp` for indexing; custom kernels only run on the GPU.
- Install and usage live in the README (people) and the skill (agents). Change both when a command changes.
- This tool grows by being used on real assets (the owner's game). When a job needed a workaround outside the tool, build
  that into the tool, and add a line to "Learned from real work" in `bench/README.md`: the job, what was weak, what changed, the
  numbers before and after. What is still open goes into the list below it; a line leaves that list when it is done.
- After a change that touches speed or memory run `cargo xtask bench speed "what changed"` with nothing heavy running, and commit
  `bench/speed.jsonl` with it. Explain or fix what it calls WORSE. One file for all runs, no copies of old results.
- Work files go into `out/`, one folder per asset with only its sources, its steps and the current result. Delete drafts and
  replaced versions in the same job.
- Keep the CLI/MCP contract stable: JSON field names, error codes and exit codes are documented in
  the skill and relied on by agents.

- `cargo fmt` (wide style, `rustfmt.toml`) and `cargo clippy --workspace --release --all-targets -- -D warnings`
  must be clean; CI runs both. Allowed lints are listed with their reason in the root `Cargo.toml`.
- Third-party code keeps its notice: add new ports or bundled files to `THIRD_PARTY_NOTICES.md` and their
  license text to `licenses/`.
- Binaries find MLX through rpaths relative to themselves (`.cargo/config.toml`); keep machine paths out
  of the repo.

## Commands

```sh
cargo build --release                       # target/release/trellis
cargo test -p trellis-mesh --release        # mesh unit tests
cargo test -p trellis-cli studio -- --ignored   # presses through Studio without a screen, pictures in target/studio
                                            # TRELLIS_REAL=1: also with the real models, a minute more
./target/release/examples/parity_flow       # after: reference/.venv/bin/python parity/ref_flow.py
cargo xtask setup                           # fresh machine: MLX, build, link ~/.local/bin/trellis
```
