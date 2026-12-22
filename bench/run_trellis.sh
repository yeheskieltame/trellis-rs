#!/bin/sh
# run_trellis.sh <trellis binary> <out dir> <image>... [-- extra generate options]
set -eu
bin=$1; out=$2; shift 2; mkdir -p "$out"; imgs=
while [ $# -gt 0 ] && [ "$1" != -- ]; do imgs="$imgs $1"; shift; done
[ $# -gt 0 ] && shift
for i in $imgs; do
  n=$(basename "$i" .png); s=$(date +%s)
  nice -n 10 "$bin" generate "$i" -o "$out/$n.glb" --faces 300000 --texture-size 2048 --no-preview --json "$@" > "$out/$n.log" 2>&1 || echo "$n FAILED"
  echo "$n $(( $(date +%s) - s ))s"
done
