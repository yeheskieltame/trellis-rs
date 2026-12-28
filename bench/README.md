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
