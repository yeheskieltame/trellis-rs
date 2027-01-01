# Contributing

Thanks for helping. Bug reports, benchmark results on other Macs and pull requests are all welcome.

## Set up

You need an Apple Silicon Mac, macOS 14 or newer, Rust and CMake.

```sh
cargo xtask setup         # downloads MLX, builds, links ~/.local/bin/trellis
trellis doctor            # what is missing
```

The mesh crate (`crates/trellis-mesh`) has no GPU code and builds on Linux too.

## Before you open a pull request

CI uses the newest stable Rust, whose clippy knows more lints than older ones: run `rustup update` first.

```sh
cargo fmt --all
cargo clippy --workspace --release --all-targets -- -D warnings
cargo test -p trellis-mesh --release
cargo test -p trellis-cli --release
```

- **Networks keep parity with the original.** If you touch anything in `crates/trellis-core` that
  changes numbers, run the matching pair in `parity/` (`parity/ref_*.py` writes the PyTorch output,
  `crates/trellis-core/examples/parity_*.rs` compares). Today fp32 agrees to about 1e-6 relative.
  Put the numbers in the pull request.
- **Keep the CLI and MCP contract.** Agents rely on the JSON field names, error codes and exit codes
  documented in `skills/trellis-3d/SKILL.md`. Add fields, don't rename or remove them.
- **Measure speed and memory.** For changes that touch them, run `cargo xtask bench speed "what changed"` with nothing heavy
  running and commit `bench/speed.jsonl` with the change. Explain what it calls WORSE.
- **Show the result.** For mesh or texture changes, attach a `trellis preview` sheet (or a Jolteon
  render) before and after.
- **Don't edit `vendor/`.** It is a patched copy of `mlx-sys`; explain the change in an issue first.
- Write docs and messages in short, plain sentences.

`AGENTS.md` has the code map and the traps we already fell into. Coding agents read it too.

## Reporting a bug

Run the command again with `--json` and paste the last line, plus `trellis doctor --json | head -c 600`.
Attach the input file if you can share it.
