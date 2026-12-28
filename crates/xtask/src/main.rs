//! The chores of this repo, instead of shell scripts: `cargo xtask setup`, `ranger` and `bench`.

mod bench;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "cargo xtask", about = "Chores of the trellis-rs repo")]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Download MLX, build `trellis` and link it into ~/.local/bin.
    Setup,
    /// Build the version of Hullyeah that `trellis edit --quads` needs into `.tools` (the release has no quads
    /// yet). Leaves a `hullyeah` you installed yourself alone.
    Tools,
    /// Rebuild examples/ranger from its text files and pictures (about 10 seconds, CPU only).
    Ranger {
        /// Also make the film (4 to 5 minutes, CPU only).
        #[arg(long)]
        film: bool,
    },
    /// Compare image to 3D models, see bench/README.md.
    #[command(subcommand)]
    Bench(bench::Bench),
}

fn main() -> Result<()> {
    match Cli::parse().task {
        Task::Setup => setup(),
        Task::Tools => tools(),
        Task::Ranger { film } => ranger(film),
        Task::Bench(b) => bench::run(b),
    }
}

/// The folder of the repo. Cargo names the folder of this crate when it runs it.
pub fn root() -> Result<PathBuf> {
    let here = std::env::var_os("CARGO_MANIFEST_DIR").context("start this with `cargo xtask`")?;
    Ok(Path::new(&here).join("../..").canonicalize()?)
}

/// Runs a program to its end, with little claim on the processor. An error if it fails.
pub fn run(program: impl AsRef<OsStr>, args: &[&OsStr], dir: &Path, quiet: bool) -> Result<()> {
    let program = program.as_ref();
    let mut c = Command::new("nice");
    c.args(["-n", "10"]).arg(program).args(args).current_dir(dir).stdin(Stdio::null());
    if quiet {
        c.stdout(Stdio::null());
    }
    let status = c.status()?;
    ensure!(status.success(), "{} failed ({status})", program.to_string_lossy());
    Ok(())
}

/// Runs a program and returns what it prints.
pub fn output(program: &str, args: &[&OsStr]) -> Result<Vec<u8>> {
    let out = Command::new(program).args(args).stdin(Stdio::null()).stderr(Stdio::inherit()).output();
    let out = out.with_context(|| format!("cannot start {program}"))?;
    ensure!(out.status.success(), "{program} failed ({})", out.status);
    Ok(out.stdout)
}

/// Words and paths as arguments.
#[macro_export]
macro_rules! args {
    ($($a:expr),* $(,)?) => { &[$(std::ffi::OsStr::new($a)),*] };
}

/// The commit that was tested here.
const HULLYEAH: [&str; 2] = ["https://github.com/wrong-nebula/hullyeah", "8f1f97c746dcc5f4b2a5a5c859e2705a7d86d4ec"];

fn tools() -> Result<()> {
    let root = root()?;
    let to = root.join(".tools");
    let [from, rev] = HULLYEAH;
    run("cargo", args!["install", "--locked", "--git", from, "--rev", rev, "--root", &to, "hullyeah-cli"], &root, false)
}

/// MLX 0.32.2, one build per macOS generation: https://pypi.org/project/mlx-metal/0.32.2/#files
fn mlx(macos: u32) -> Result<(u32, &'static str, &'static str)> {
    Ok(match macos {
        14 => (
            14,
            "f7/ab/ba1952908c5d2a5070cf1cfbfea0161c4751ea62299e2776819810917483",
            "3825fff379dbc107dd3413e564a06caeaa24819910ec49c0439e454c06a1b9b8",
        ),
        15..=25 => (
            15,
            "79/ec/34f37376e26d537fadffb99af3a760d6545e37f5e1a30a552baadf237fc5",
            "55a369250d220b2cf10213a87a2ac1b1a420608c5b35b1df4e7147ac8e32f121",
        ),
        26.. => (
            26,
            "dd/cd/4e50bf325100e7165e13d025f264362bf0009196269f9eaf87f2c6e738a2",
            "e6abeac9ac5265830c9c1541b6f96e9be37a85c2446763a46ad466c63a3837ab",
        ),
        _ => bail!("MLX needs macOS 14 or newer"),
    })
}

/// curl, shasum and unzip come with every Mac, so this needs no network or crypto crates.
fn fetch_mlx(dist: &Path) -> Result<()> {
    let version = String::from_utf8(output("sw_vers", args!["-productVersion"])?)?;
    let (os, hash, sha) = mlx(version.split('.').next().unwrap_or("").trim().parse()?)?;
    let url = format!("https://files.pythonhosted.org/packages/{hash}/mlx_metal-0.32.2-py3-none-macosx_{os}_0_arm64.whl");
    // Next to its place, so that the move at the end cannot leave half a copy.
    let tmp = dist.join("download");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let zip = tmp.join("mlx.zip");
    run("curl", args!["-fL", "--retry", "3", "-o", &zip, &url], dist, false)?;
    let sum = String::from_utf8(output("shasum", args!["-a", "256", &zip])?)?;
    ensure!(sum.split_whitespace().next() == Some(sha), "the MLX download is not the released file (its SHA-256 differs)");
    run("unzip", args!["-q", &zip, "mlx/*", "-d", &tmp], dist, true)?;
    let place = dist.join("mlx");
    if place.exists() {
        std::fs::remove_dir_all(&place)?;
    }
    std::fs::rename(tmp.join("mlx"), &place)?;
    std::fs::remove_dir_all(&tmp)?;
    Ok(())
}

fn setup() -> Result<()> {
    let root = root()?;
    ensure!(cfg!(all(target_os = "macos", target_arch = "aarch64")), "trellis needs a Mac with Apple Silicon (M1 or newer)");
    // Said now, not after minutes of building.
    ensure!(Command::new("cmake").arg("--version").output().is_ok(), "CMake is missing: brew install cmake");
    let dist = root.join(".mlx-dist");
    if !dist.join("mlx/lib/libmlx.dylib").is_file() {
        std::fs::create_dir_all(&dist)?;
        fetch_mlx(&dist)?;
    }
    run("cargo", args!["build", "--release", "-p", "trellis-cli"], &root, false)?;
    let bin = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?).join(".local/bin");
    std::fs::create_dir_all(&bin)?;
    let link = bin.join("trellis");
    if link.symlink_metadata().is_ok() {
        std::fs::remove_file(&link)?;
    }
    std::os::unix::fs::symlink(root.join("target/release/trellis"), &link)?;
    println!("installed: {}", link.display());
    if !std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).any(|p| p == bin) {
        println!("your shell does not look there yet. Run this once, then open a new terminal:");
        println!("  echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.zshrc");
    }
    println!("try it now:   trellis ui examples/ranger/ranger.glb");
    println!("for photos:   trellis setup   (downloads the models, about 15 GB, once)");
    Ok(())
}

/// Needs sculta and bonedry, for the film also jolteon and ffmpeg.
fn ranger(film: bool) -> Result<()> {
    let root = root()?;
    let dir = root.join("examples/ranger");
    std::fs::create_dir_all(dir.join("out"))?;
    let trellis = root.join("target/release/trellis");
    ensure!(trellis.is_file(), "build trellis first: cargo xtask setup");
    let trellis = |line: &str| run(&trellis, &line.split(' ').map(OsStr::new).collect::<Vec<_>>(), &dir, false);
    for part in ["clothes", "legs"] {
        let (from, to) = (format!("{part}.sculta"), format!("out/{part}.glb"));
        run("sculta", args!["eval", "--strict", "--scene", "--out", &to, &from], &dir, true)?;
    }
    for part in ["head", "gloves"] {
        trellis(&format!("sculpt {part}.json -o out/{part}.glb --no-preview --json"))?;
    }
    trellis("paint paint.json -o out/ranger.glb --no-preview --json")?;
    trellis("rig out/ranger.glb -o out/ranger.rigged.glb --json")?;
    if film {
        // Six loops of the walk while he turns once, then a look at his face.
        trellis("film out/ranger.rigged.glb -o out/walk.mp4 --clip walk --seconds 6.8 --json")?;
        trellis("film out/ranger.rigged.glb -o out/face.mp4 --clip idle --seconds 3.2 --zoom 4.2 --look 0.9 --from -38 --sweep 76 --json")?;
        std::fs::write(dir.join("out/list.txt"), "file walk.mp4\nfile face.mp4\n")?;
        run("ffmpeg", args!["-v", "error", "-y", "-f", "concat", "-i", "out/list.txt", "-c", "copy", "out/ranger.mp4"], &dir, false)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_macos_gets_its_mlx() {
        assert!(super::mlx(13).is_err());
        assert_eq!([14, 15, 25, 26, 27].map(|v| super::mlx(v).unwrap().0), [14, 15, 15, 26, 26]);
    }
}
