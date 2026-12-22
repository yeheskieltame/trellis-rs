#!/usr/bin/env bash
# Builds `trellis` and links it into ~/.local/bin. Needs Rust, CMake and an Apple Silicon Mac.
# MLX comes prebuilt from its official release on PyPI (no Python and no Metal toolchain needed).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

if [ ! -f .mlx-dist/mlx/lib/libmlx.dylib ]; then
  # MLX 0.32.2, one build per macOS generation. https://pypi.org/project/mlx-metal/0.32.2/#files
  case "$(sw_vers -productVersion | cut -d. -f1)" in
    14) OS=14 HASH=f7/ab/ba1952908c5d2a5070cf1cfbfea0161c4751ea62299e2776819810917483
        SHA=3825fff379dbc107dd3413e564a06caeaa24819910ec49c0439e454c06a1b9b8 ;;
    1[5-9]) OS=15 HASH=79/ec/34f37376e26d537fadffb99af3a760d6545e37f5e1a30a552baadf237fc5
        SHA=55a369250d220b2cf10213a87a2ac1b1a420608c5b35b1df4e7147ac8e32f121 ;;
    2[6-9]) OS=26 HASH=dd/cd/4e50bf325100e7165e13d025f264362bf0009196269f9eaf87f2c6e738a2
        SHA=e6abeac9ac5265830c9c1541b6f96e9be37a85c2446763a46ad466c63a3837ab ;;
    *) echo "MLX needs macOS 14 or newer" >&2; exit 1 ;;
  esac
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  curl -fL --retry 3 -o "$TMP/mlx.zip" \
    "https://files.pythonhosted.org/packages/${HASH}/mlx_metal-0.32.2-py3-none-macosx_${OS}_0_arm64.whl"
  echo "${SHA}  $TMP/mlx.zip" | shasum -a 256 -c -
  unzip -q "$TMP/mlx.zip" 'mlx/*' -d "$TMP/out"
  mkdir -p .mlx-dist
  rm -rf .mlx-dist/mlx
  mv "$TMP/out/mlx" .mlx-dist/mlx
fi

nice -n 10 cargo build --release -p trellis-cli
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/target/release/trellis" "$HOME/.local/bin/trellis"
echo "installed: $HOME/.local/bin/trellis"
echo "next: trellis doctor   (then: trellis setup, to download the models)"
