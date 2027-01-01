# Benchmarks

Three things live here: how the shapes compare with other models, how fast and light the tool is, and what real work taught us.

# Comparing image to 3D models

Eight real objects with a known shape (4 Google Scanned Objects, CC BY 4.0, from the GoogleResearch
collection on Gazebo Fuel; 4 Poly Haven, CC0, `cargo xtask bench polyhaven`) are
rendered to a photo. Each model rebuilds the object, the result is fitted to the real one and the
visible surface is measured. Everything lands in `out/bench`.

| Model | Objects | Mean distance | Within 1% | Within 2% | Normals |
|---|---|---|---|---|---|
| TRELLIS.2 512 | 8 | 0.95% | 68.8 | 86.6 | 0.839 |
| TRELLIS.2 512 `--turbo` | 8 | 0.94% | 69.1 | 86.8 | 0.845 |
| Hunyuan3D 2.0, 50 steps | 8 | 1.44% | 52.6 | 75.8 | 0.820 |
| Hunyuan3D 2.0 turbo, 5 steps | 8 | 1.58% | 49.0 | 73.3 | 0.814 |

Distances are a share of the longest side. Measured 2026-12-21 (`--turbo` 2026-12-28), one seed (42). Not finished: TRELLIS.2 1024
(1 of 8), Pixal3D, Hunyuan3D 2.1.

What to keep in mind:
- Eight objects and one seed show a direction, not a ranking for every kind of object.
- Hunyuan is shape only. Its texture stage is tied to CUDA and was not run.
- Its hierarchical decoder rounds coordinates to integers and fails. `run_hunyuan.py` corrects that.
- Seconds measured on a busy Mac are not a fair speed test.
- The test photos were made once with Blender (`render_gt.py`). Everything after that runs without it.
- 16 GB is tight: close other heavy apps before the 1024 modes, or they swap and take 4 times as long.

```sh
cargo xtask bench run out/bench/gen/trellis512 out/bench/img/*.png -- --pipeline 512
cd out/bench && ../../reference/.venv-hunyuan/bin/python ../../bench/run_hunyuan.py 2.0 gen/hy20 img/*.png
cargo xtask bench score                      # table per model
cargo xtask bench pictures trellis512 hy20   # out/bench/pics/clay.png, rendered with Jolteon
```

# Speed and memory

```sh
cargo xtask bench speed "what changed"          # about 4 minutes; --cpu leaves the GPU alone, --full adds the best quality
```

Runs the usual jobs and adds a line per job to `bench/speed.jsonl`: seconds, seconds of all cores together, the highest memory
use (the GPU's included), commit and chip. It prints the change against the last run on the same chip and calls out what got more
than a tenth worse. Other programs make the seconds worse, much less the memory: close them first, and trust a change in seconds
only when the core seconds agree.

| Measured 2027-01-02 on an M5, 16 GB | Seconds | Peak memory |
|---|---|---|
| `generate --pipeline 512 --turbo`, hair | 97 | 5.2 GB (12.0 before) |
| `export`, 1 million faces | 16 | 3.0 GB |
| `export --close 3`, 1 million faces | 18 | 2.9 GB |
| `edit` to 60,000 faces with a normal map | 3.1 | 3.1 GB |
| `sculpt` a head | 1.1 | 0.4 GB |

# Learned from real work

![Paijo: the drawing, then three views of the 3D head made from it](../docs/img/head.jpg)

| Date | Job | What was weak | What changed |
|---|---|---|---|
| 2027-01-02 | Paijo's head with long wild hair, from one drawing: 769,000 faces, and 60,000 for the game | Pits and slits all over the hair, closed by a script outside the tool | `--close` |
| 2027-01-02 | The first run of `bench speed` | `generate --pipeline 512 --turbo` peaked at 12.0 GB, each stage needs 3 to 4.3 | MLX may keep 1 GB of freed buffers, not all: 5.2 GB, same seconds, same output bit for bit |

Still open, found in the same job:
- Eyes and face paint from `generate` are blurred. Projecting the drawing onto the face, fitted by about 50 landmarks, fixed it.
  `paint` needs landmarks for that; today it only takes scale and origin.
- Thin lines show along the borders of texture charts on smooth skin in close-ups.
- `1024_cascade` is slow on long wild hair: 46 s per step for the shape (8.8 GB), 10 minutes for that stage. Use `512` there.
- No separate eyes and mouth, so no blinking or talking.
