//! The benchmark of `bench/README.md`. Everything lands in `out/bench`.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use clap::Subcommand;
use serde_json::Value;

use crate::{args, output, root, run as start};

#[derive(Subcommand)]
pub enum Bench {
    /// Make a model from every photo with `trellis generate`. Uses the GPU.
    Run {
        /// Folder for the models, for example out/bench/gen/trellis512.
        out: PathBuf,
        #[arg(required = true)]
        photos: Vec<PathBuf>,
        /// More options for `trellis generate`, after `--`.
        #[arg(last = true)]
        options: Vec<String>,
    },
    /// Measure every model in out/bench/gen against the real objects and print a line per generator.
    Score,
    /// Draw out/bench/pics/clay.png: a row per object with the photo, the real shape, then each model.
    Pictures {
        #[arg(required = true)]
        models: Vec<String>,
    },
    /// Download one Poly Haven model (CC0) as glTF.
    Polyhaven { asset: String, dir: PathBuf },
}

pub fn run(b: Bench) -> Result<()> {
    match b {
        Bench::Run { out, photos, options } => generate(&out, &photos, &options),
        Bench::Score => score(),
        Bench::Pictures { models } => pictures(&models),
        Bench::Polyhaven { asset, dir } => polyhaven(&asset, &dir),
    }
}

fn stem(p: &Path) -> String {
    p.file_stem().unwrap_or_default().to_string_lossy().into()
}

/// What is in a folder, in order.
fn list(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = std::fs::read_dir(dir).with_context(|| format!("cannot read {}", dir.display()))?;
    let mut all = entries.map(|e| Ok(e?.path())).collect::<Result<Vec<_>>>()?;
    all.sort();
    Ok(all)
}

fn truths(bench: &Path) -> Result<Vec<PathBuf>> {
    Ok(list(&bench.join("truth"))?.into_iter().filter(|p| p.extension().is_some_and(|e| e == "glb")).collect())
}

/// Builds and returns the program that measures.
fn compare_shape(root: &Path) -> Result<PathBuf> {
    start("cargo", args!["build", "-q", "--release", "-p", "trellis-mesh", "--example", "compare_shape"], root, false)?;
    Ok(root.join("target/release/examples/compare_shape"))
}

fn generate(out: &Path, photos: &[PathBuf], options: &[String]) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let trellis = root()?.join("target/release/trellis");
    for photo in photos {
        let (name, since) = (stem(photo), Instant::now());
        let log = std::fs::File::create(out.join(format!("{name}.log")))?;
        let status = Command::new("nice")
            .args(["-n", "10"])
            .arg(&trellis)
            .arg("generate")
            .arg(photo)
            .arg("-o")
            .arg(out.join(format!("{name}.glb")))
            .args(["--faces", "300000", "--texture-size", "2048", "--no-preview", "--json"])
            .args(options)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .status()?;
        println!("{name} {}s{}", since.elapsed().as_secs(), if status.success() { "" } else { " FAILED" });
    }
    Ok(())
}

fn score() -> Result<()> {
    let root = root()?;
    let (bench, compare) = (root.join("out/bench"), compare_shape(&root)?);
    let generators = list(&bench.join("gen"))?;
    let mut lines = String::new();
    for truth in truths(&bench)? {
        let name = truth.file_name().unwrap_or_default();
        let made: Vec<PathBuf> = generators.iter().map(|g| g.join(name)).filter(|p| p.is_file()).collect();
        if made.is_empty() {
            continue;
        }
        let mut a = args!["-n", "10", &compare, &truth].to_vec();
        a.extend(made.iter().map(|p| p.as_os_str()));
        lines += &String::from_utf8(output("nice", &a)?)?;
    }
    std::fs::write(bench.join("scores.jsonl"), &lines)?;
    print!("{}", table(&lines)?);
    Ok(())
}

/// A line per generator, the mean over its objects.
fn table(scores: &str) -> Result<String> {
    let mut by: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for line in scores.lines() {
        let v: Value = serde_json::from_str(line)?;
        let file = Path::new(v["file"].as_str().context("a score without a file")?);
        let generator = file.parent().and_then(Path::file_name).unwrap_or_default().to_string_lossy().into();
        by.entry(generator).or_default().push(v);
    }
    let mut out = String::new();
    for (generator, all) in by {
        let mean = |key: &str| all.iter().filter_map(|v| v[key].as_f64()).sum::<f64>() / all.len() as f64;
        out += &format!(
            "{generator}  n={}  distance {:.2}%  F1% {:.1}  F2% {:.1}  normals {:.3}\n",
            all.len(),
            mean("distance") * 100.0,
            mean("f_0.01") * 100.0,
            mean("f_0.02") * 100.0,
            mean("normals"),
        );
    }
    Ok(out)
}

/// Every shape is fitted to the real one and seen from the camera of the photo.
fn pictures(models: &[String]) -> Result<()> {
    const S: u32 = 256;
    let root = root()?;
    let (bench, compare) = (root.join("out/bench"), compare_shape(&root)?);
    let (fit, clay) = (bench.join("pics/fit"), bench.join("pics/clay"));
    std::fs::create_dir_all(&fit)?;
    std::fs::create_dir_all(&clay)?;
    let truths = truths(&bench)?;
    let columns: Vec<&str> = std::iter::once("truth").chain(models.iter().map(String::as_str)).collect();
    let mut sheet = image::RgbaImage::from_pixel((columns.len() as u32 + 1) * S, truths.len() as u32 * S, image::Rgba([255; 4]));
    for (row, truth) in truths.iter().enumerate() {
        let name = stem(truth);
        let made: Vec<PathBuf> = models.iter().map(|m| bench.join(format!("gen/{m}/{name}.glb"))).filter(|p| p.is_file()).collect();
        let mut a = args!["--fitted", &fit, truth].to_vec();
        a.extend(made.iter().map(|p| p.as_os_str()));
        start(&compare, &a, &bench, true)?;
        let mut put = |column: usize, file: &Path| -> Result<()> {
            if file.is_file() {
                let i = image::open(file)?.resize_exact(S, S, image::imageops::FilterType::Lanczos3).into_rgba8();
                image::imageops::overlay(&mut sheet, &i, column as i64 * S as i64, row as i64 * S as i64);
            }
            Ok(())
        };
        put(0, &bench.join(format!("img/{name}.png")))?;
        for (k, m) in columns.iter().enumerate() {
            let (stl, png) = (fit.join(format!("{m}_{name}.stl")), clay.join(format!("{m}_{name}.png")));
            if stl.is_file() {
                render(&stl, &png, &clay)?;
                put(k + 1, &png)?;
            }
        }
    }
    let file = bench.join("pics/clay.png");
    sheet.save(&file)?;
    println!("{}: photo, {}", file.display(), columns.join(", "));
    Ok(())
}

/// In grey clay, on the processor: the GPU may be busy with a model.
fn render(stl: &Path, png: &Path, dir: &Path) -> Result<()> {
    let job = dir.join("job.jolt");
    std::fs::write(
        &job,
        format!(
            r#"m = import("{}", as="m") | mat("clay", base=(0.55, 0.55, 0.57), rough=0.6)
rig = env("studio_soft", ev=0) + area_light("key", size=(1.2, 1.2), ev=3.0) | aim(m, az=-40, el=40, dist=4)
cam = camera(fov=24, pos=(0, -3.007, 1.094), target=(0, 0, 0))
render(engine="fast", res=(512, 512), transparent=true)
"#,
            stl.display()
        ),
    )?;
    let done = start("jolteon", args!["eval", "--no-strict", "--backend", "cpu", "--out", png, &job], dir, true);
    std::fs::remove_file(&job)?;
    done
}

fn polyhaven(asset: &str, dir: &Path) -> Result<()> {
    ensure!(asset.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "{asset} is not the name of an asset");
    let get = |url: &str| output("curl", args!["-sf", "--proto", "=https", "--", url]);
    let files: Value = serde_json::from_slice(&get(&format!("https://api.polyhaven.com/files/{asset}"))?)?;
    let gltf = &files["gltf"]["1k"]["gltf"];
    let url = gltf["url"].as_str().context("Poly Haven has no glTF of this asset")?;
    let mut all = vec![(url.rsplit('/').next().unwrap_or_default(), url)];
    for (path, file) in gltf["include"].as_object().into_iter().flatten() {
        all.push((path, file["url"].as_str().context("a file without an address")?));
    }
    for (path, url) in all {
        // The names come from the internet: they must stay inside the folder.
        ensure!(inside(path), "bad path {path}");
        let to = dir.join(path);
        std::fs::create_dir_all(to.parent().unwrap_or(dir))?;
        std::fs::write(&to, get(url)?)?;
        println!("{}", to.display());
    }
    Ok(())
}

fn inside(path: &str) -> bool {
    !path.is_empty() && Path::new(path).components().all(|c| matches!(c, Component::Normal(_)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_become_means_per_generator() {
        let line = |g: &str, d: f64| format!(r#"{{"file":"/x/gen/{g}/duck.glb","distance":{d},"f_0.01":0.5,"f_0.02":0.8,"normals":0.9}}"#);
        let t = table(&[line("b", 0.01), line("a", 0.03), line("b", 0.02)].join("\n")).unwrap();
        assert_eq!(
            t,
            "a  n=1  distance 3.00%  F1% 50.0  F2% 80.0  normals 0.900\nb  n=2  distance 1.50%  F1% 50.0  F2% 80.0  normals 0.900\n"
        );
    }

    #[test]
    fn downloads_stay_in_their_folder() {
        assert!(inside("textures/duck_1k.jpg"));
        assert!(!inside("../duck.jpg") && !inside("/etc/duck") && !inside("a/../../b") && !inside(""));
    }
}
