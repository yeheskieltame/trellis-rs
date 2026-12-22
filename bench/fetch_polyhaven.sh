#!/bin/sh
# Download one Poly Haven model (CC0) as glTF: fetch_polyhaven.sh <asset> <dir>
set -eu
mkdir -p "$2"
curl -sf "https://api.polyhaven.com/files/$1" | jq -r '.gltf["1k"].gltf | (.url + "\t" + (.url|split("/")|last)), (.include|to_entries[]|(.value.url + "\t" + .key))' |
while IFS="$(printf '\t')" read -r url path; do
  case "$path" in /*|*..*) echo "bad path $path" >&2; exit 1;; esac
  mkdir -p "$2/$(dirname "$path")"; curl -sf -o "$2/$path" "$url"
done
