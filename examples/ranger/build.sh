#!/bin/sh
# Builds the ranger from the text files and pictures in this folder: about 10 seconds, plus the film
# (4 to 5 minutes, CPU only). Needs trellis, sculta, bonedry, jolteon and ffmpeg.
#   ./build.sh           the model
#   ./build.sh --film    the model and the film
set -eu
cd "$(dirname "$0")"
mkdir -p out
for part in clothes legs; do sculta eval --strict --scene --out out/$part.glb $part.sculta </dev/null >/dev/null; done
for part in head gloves; do trellis sculpt $part.json -o out/$part.glb --no-preview --json; done
trellis paint paint.json -o out/ranger.glb --no-preview --json
trellis rig out/ranger.glb -o out/ranger.rigged.glb --json
[ "${1:-}" = --film ] || exit 0
# Six loops of the walk while he turns once, then a look at his face.
trellis film out/ranger.rigged.glb -o out/walk.mp4 --clip walk --seconds 6.8 --json
trellis film out/ranger.rigged.glb -o out/face.mp4 --clip idle --seconds 3.2 --zoom 4.2 --look 0.9 --from -38 --sweep 76 --json
printf 'file walk.mp4\nfile face.mp4\n' > out/list.txt
ffmpeg -v error -y -f concat -i out/list.txt -c copy out/ranger.mp4 </dev/null
