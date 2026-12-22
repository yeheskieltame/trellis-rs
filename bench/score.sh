#!/bin/sh
# score.sh: compare every model in out/bench/gen with the real objects, one line per result.
set -eu
cd "$(dirname "$0")/../out/bench"
for t in truth/*.glb; do
  n=$(basename "$t")
  set -- gen/*/"$n"; [ -e "$1" ] || continue
  nice -n 10 ../../target/release/examples/compare_shape "$t" "$@"
done > scores.jsonl
jq -rs 'map(. + {m: (.file|split("/")[1])}) | group_by(.m)[] | (length) as $n | [.[0].m, "n=\($n)",
  "distance \((map(.distance)|add/$n*1e4|round)/100)%", "F1% \(map(."f_0.01")|add/$n*1000|round/10)", "F2% \(map(."f_0.02")|add/$n*1000|round/10)",
  "normals \(map(.normals)|add/$n*1000|round/1000)"] | join("  ")' scores.jsonl
