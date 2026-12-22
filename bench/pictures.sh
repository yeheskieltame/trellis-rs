#!/bin/sh
# pictures.sh <model>...: out/bench/pics/clay.png, a row per object: photo, real object, then each model.
# Every shape is fitted to the real one (compare_shape) and seen from the photo's camera (Jolteon).
set -eu
cd "$(dirname "$0")/../out/bench"; mkdir -p pics/fit pics/clay
models=$*; root=$(pwd)
for t in truth/*.glb; do n=$(basename "$t" .glb); gens=
  for m in $models; do [ -e "gen/$m/$n.glb" ] && gens="$gens gen/$m/$n.glb"; done
  nice -n 10 ../../target/release/examples/compare_shape --fitted pics/fit "$t" $gens > /dev/null
  for m in truth $models; do f="$root/pics/fit/${m}_$n.stl"; [ -e "$f" ] || continue
    cat > pics/clay/job.jolt <<J
m = import("$f", as="m") | mat("clay", base=(0.55, 0.55, 0.57), rough=0.6)
rig = env("studio_soft", ev=0) + area_light("key", size=(1.2, 1.2), ev=3.0) | aim(m, az=-40, el=40, dist=4)
cam = camera(fov=24, pos=(0, -3.007, 1.094), target=(0, 0, 0))
render(engine="fast", res=(512, 512), transparent=true)
J
    jolteon eval pics/clay/job.jolt --out "pics/clay/${m}_$n.png" > /dev/null
  done
done
rm pics/clay/job.jolt
../../reference/.venv/bin/python - truth $models <<'PY'
import sys, glob, os
from PIL import Image, ImageDraw
models = sys.argv[1:]
names = sorted(os.path.basename(p)[:-4] for p in glob.glob("truth/*.glb"))
S = 256; sheet = Image.new("RGB", ((len(models) + 1) * S, len(names) * S + 20), "white"); d = ImageDraw.Draw(sheet)
for c, m in enumerate(["photo"] + models):
    d.text((c * S + 6, 4), m, fill="black")
    for r, n in enumerate(names):
        p = f"img/{n}.png" if m == "photo" else f"pics/clay/{m}_{n}.png"
        if os.path.exists(p):
            i = Image.open(p).convert("RGBA").resize((S, S)); sheet.paste(i, (c * S, r * S + 20), i)
sheet.save("pics/clay.png")
PY
