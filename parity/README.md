# Parity checks

Each network in `crates/trellis-core` is checked against the PyTorch original. A `ref_*.py` script runs
the upstream code and writes inputs and outputs to `parity/data/`; the matching
`crates/trellis-core/examples/parity_*.rs` runs ours on the same inputs and prints the difference.

None of this is needed to build or run `trellis`.

## Set up once

Clone the originals into `reference/` (ignored by git). The commits we compared against:

```sh
mkdir -p reference && cd reference
git clone https://github.com/microsoft/TRELLIS.2 && git -C TRELLIS.2 checkout 75fbf01
git clone https://github.com/JeffreyXiang/CuMesh && git -C CuMesh checkout 12289e1
git clone https://github.com/TencentARC/Pixal3D && git -C Pixal3D checkout f7cf384    # Pixal3D only
git clone https://github.com/valeoai/NAF && git -C NAF checkout 37f2dfc               # Pixal3D only
uv venv .venv && VIRTUAL_ENV=.venv uv pip install torch safetensors pillow numpy opencv-python-headless
```

The 1024 flow scripts need TRELLIS.2 to use plain SDPA attention on Apple GPUs; each script says what
else it needs in its first lines.

## Run a pair

```sh
reference/.venv/bin/python parity/ref_flow.py      # writes parity/data/flow.safetensors
cargo run --release --example parity_flow -p trellis-core
```

fp32 agrees to about 1e-6 relative today. Keep the CPU light: PyTorch runs with 2 threads.
