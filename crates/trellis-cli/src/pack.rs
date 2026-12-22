//! `trellis pack`: from any model to a folder a game can use. Our own cleanup writes the model and its
//! levels of detail, Hullyeah the collision hulls, Jolteon the beauty render. A tool that is missing
//! or fails only leaves its file out, with the reason in `skipped`.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use trellis_mesh::edit::EditOptions;

use crate::errors::InvalidInput;
use crate::run::{self, absolute, EditJob};
use crate::setup;

/// A tool that takes longer than this hangs.
const TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Deserialize)]
pub struct PackJob {
    /// GLB, OBJ or STL.
    pub input: PathBuf,
    /// Default: `<input>.pack` next to it.
    #[serde(default)]
    pub output_dir: Option<PathBuf>,
    /// Most convex pieces for collision; 0 leaves it out.
    #[serde(default = "default_hulls")]
    pub hulls: usize,
    #[serde(default = "default_true")]
    pub render: bool,
    #[serde(default = "default_true")]
    pub preview: bool,
    #[serde(default)]
    pub options: EditOptions,
}

pub const DEFAULT_HULLS: usize = 8;
pub const DEFAULT_FACES: usize = 20_000;
pub const DEFAULT_LODS: usize = 2;

fn default_hulls() -> usize {
    DEFAULT_HULLS
}

pub fn default_true() -> bool {
    true
}

pub fn check(p: &PackJob) -> Result<()> {
    if p.hulls > 64 {
        return Err(InvalidInput(format!("hulls must be 0 to 64, not {}", p.hulls)).into());
    }
    p.options.validate().map_err(|e| InvalidInput(e.to_string()).into())
}

pub fn pack(p: &PackJob) -> Result<Value> {
    let t0 = Instant::now();
    check(p)?;
    let stem = p.input.file_stem().context("the input has no file name")?.to_string_lossy().into_owned();
    let dir = p.output_dir.clone().unwrap_or_else(|| p.input.with_extension("pack"));
    if !p.input.is_file() {
        return Err(InvalidInput(format!("model {} does not exist", p.input.display())).into());
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    // What every game asset wants; the rest is up to the caller.
    let mut options = p.options.clone();
    options.faces.get_or_insert(DEFAULT_FACES);
    options.normal_map = true;
    options.remove_hidden = true;
    options.ground = true;
    let model = dir.join(format!("{stem}.glb"));
    ensure!(absolute(&model) != absolute(&p.input), InvalidInput("the output folder would overwrite the input".into()));
    let edited = run::edit(&EditJob { input: p.input.clone(), output: Some(model.clone()), preview: p.preview, options })?;

    let mut files: Vec<Value> = Vec::new();
    for (level, f) in edited["files"].as_array().into_iter().flatten().enumerate() {
        let mut f = f.clone();
        f["role"] = json!(if level == 0 { "model" } else { "lod" });
        f["lod"] = json!(level);
        files.push(f);
    }
    if p.preview {
        files.push(json!({ "role": "preview", "path": edited["preview"] }));
    }
    // The edit works on the resting shape. The moving model goes along as it is, so nothing is lost.
    let moves = |what: &Value| matches!(what.as_str(), Some("animations" | "skeleton and skin weights"));
    if edited["not_supported"].as_array().is_some_and(|a| a.iter().any(moves)) {
        let animated = dir.join(format!("{stem}.animated.glb"));
        let bytes = std::fs::copy(&p.input, &animated).with_context(|| format!("writing {}", animated.display()))?;
        files.push(json!({ "role": "animated", "path": absolute(&animated), "faces": edited["before"]["faces"], "bytes": bytes }));
    }
    let mut skipped = Vec::new();
    let mut step = |name: &str, wanted: bool, make: &dyn Fn() -> Result<Value>| {
        if !wanted {
            return;
        }
        match make() {
            Ok(f) => files.push(f),
            Err(e) => skipped.push(json!({ "step": name, "reason": format!("{e:#}") })),
        }
    };
    step("collision", p.hulls > 0, &|| collision(&model, &dir.join(format!("{stem}.collision.glb")), &stem, p.hulls));
    step("render", p.render, &|| render(&model, &dir.join(format!("{stem}.render.png"))));

    let manifest = dir.join("asset.json");
    // Paths in the manifest are relative, so the folder can be moved.
    let local: Vec<Value> = files
        .iter()
        .cloned()
        .map(|mut f| {
            f["path"] = json!(Path::new(f["path"].as_str().unwrap_or_default()).file_name().map(|n| n.to_string_lossy()));
            f
        })
        .collect();
    let about = json!({ "name": stem, "units": "m", "up": "y", "files": local, "mesh": edited["after"], "skipped": skipped, "not_supported": edited["not_supported"] });
    std::fs::write(&manifest, serde_json::to_string_pretty(&about)?)?;
    Ok(json!({
        "type": "result", "ok": true,
        "output": absolute(&model), "folder": absolute(&dir), "manifest": absolute(&manifest), "preview": edited["preview"],
        "before": edited["before"], "after": edited["after"], "files": files, "skipped": skipped, "steps": edited["steps"],
        "not_supported": edited["not_supported"],
        "timings_s": { "total": (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0 },
    }))
}

/// Runs a companion tool and returns its stdout. They do not all report failure in the exit code, so
/// callers also check what was written.
pub fn tool(name: &str, args: &[&std::ffi::OsStr]) -> Result<String> {
    let path = setup::find_tool(name).with_context(|| match name {
        "ffmpeg" => "ffmpeg is not installed (brew install ffmpeg)".to_string(),
        _ => format!("{name} is not installed (github.com/wrong-nebula/{name})"),
    })?;
    let log = tempfile(name);
    let file = std::fs::File::create(&log)?;
    let mut child = Command::new(path)
        .args(args)
        .stdin(Stdio::null())
        .stdout(file.try_clone()?)
        .stderr(file)
        .spawn()
        .with_context(|| format!("starting {name}"))?;
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if start.elapsed() > TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let text = String::from_utf8_lossy(&std::fs::read(&log).unwrap_or_default()).into_owned();
    let _ = std::fs::remove_file(&log);
    match status {
        None => bail!("{name} did not finish within {} s", TIMEOUT.as_secs()),
        Some(s) if !s.success() => bail!("{name} failed: {}", text.lines().last().unwrap_or("no message")),
        Some(_) => Ok(text),
    }
}

pub fn tempfile(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("trellis-{}-{n}-{name}", std::process::id()))
}

/// Convex hulls around the model, named `UCX_<name>_01` and so on as Unreal and Godot expect.
fn collision(model: &Path, out: &Path, name: &str, hulls: usize) -> Result<Value> {
    let full = tempfile("hulls.glb");
    let script = format!("weld(eps=1e-5) | decompose(max_hulls={hulls})");
    let args = ["eval".as_ref(), "--in".as_ref(), model.as_os_str(), "--no-strict".as_ref(), "--quiet".as_ref(), "-e".as_ref()];
    let said = tool("hullyeah", &[&args[..], &[script.as_ref(), "--glb".as_ref(), full.as_os_str()]].concat())?;
    let bytes = std::fs::read(&full).with_context(|| format!("hullyeah wrote no hulls: {}", said.trim()))?;
    let _ = std::fs::remove_file(&full);
    let (glb, count, faces) = only_hulls(&bytes, name)?;
    std::fs::write(out, &glb)?;
    Ok(json!({ "role": "collision", "path": absolute(out), "hulls": count, "faces": faces, "bytes": glb.len() }))
}

/// Hullyeah writes the hulls next to the model; this keeps the hulls. Returns the GLB, how many hulls
/// it has and their triangles.
fn only_hulls(glb: &[u8], name: &str) -> Result<(Vec<u8>, usize, u64)> {
    let u32_at = |at: usize| glb.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    let json_len = u32_at(12).context("not a GLB")?;
    let doc: Value = serde_json::from_slice(glb.get(20..20 + json_len).context("cut short")?)?;
    let bin = glb.get(28 + json_len..).context("no binary chunk")?;
    let (mut nodes, mut meshes, mut accessors, mut views, mut data, mut faces) = (vec![], vec![], vec![], vec![], Vec::new(), 0);
    let mut copy = |index: &Value| -> Result<usize> {
        let mut a = doc["accessors"][index.as_u64().context("accessor")? as usize].clone();
        let mut v = doc["bufferViews"][a["bufferView"].as_u64().context("buffer view")? as usize].clone();
        let from = v["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = v["byteLength"].as_u64().context("byteLength")? as usize;
        while data.len() % 4 != 0 {
            data.push(0);
        }
        v["byteOffset"] = json!(data.len());
        data.extend_from_slice(bin.get(from..from + len).context("buffer view out of range")?);
        a["bufferView"] = json!(views.len());
        views.push(v);
        accessors.push(a);
        Ok(accessors.len() - 1)
    };
    for node in doc["nodes"].as_array().into_iter().flatten() {
        let (Some(mesh), true) = (node["mesh"].as_u64(), node["name"].as_str().is_some_and(|n| n.starts_with("UCX_"))) else { continue };
        let p = &doc["meshes"][mesh as usize]["primitives"][0];
        let (position, indices) = (copy(&p["attributes"]["POSITION"])?, copy(&p["indices"])?);
        faces += doc["accessors"][p["indices"].as_u64().unwrap_or(0) as usize]["count"].as_u64().unwrap_or(0) / 3;
        let label = format!("UCX_{name}_{:02}", meshes.len() + 1);
        let mut node = node.clone();
        node["name"] = json!(label);
        node["mesh"] = json!(meshes.len());
        nodes.push(node);
        meshes.push(json!({ "name": label, "primitives": [{ "attributes": { "POSITION": position }, "indices": indices }] }));
    }
    ensure!(!meshes.is_empty(), "hullyeah found no hulls");
    let count = meshes.len();
    while data.len() % 4 != 0 {
        data.push(0);
    }
    let doc = json!({
        "asset": { "version": "2.0", "generator": "trellis-rs, hulls by hullyeah" },
        "scene": 0, "scenes": [{ "nodes": (0..count).collect::<Vec<_>>() }],
        "nodes": nodes, "meshes": meshes, "accessors": accessors, "bufferViews": views, "buffers": [{ "byteLength": data.len() }],
    });
    let mut text = serde_json::to_vec(&doc)?;
    while text.len() % 4 != 0 {
        text.push(b' ');
    }
    let mut out = Vec::with_capacity(28 + text.len() + data.len());
    out.extend_from_slice(b"glTF");
    for n in [2, 28 + text.len() + data.len(), text.len()] {
        out.extend_from_slice(&(n as u32).to_le_bytes());
    }
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&text);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&data);
    Ok((out, count, faces))
}

fn render(model: &Path, out: &Path) -> Result<Value> {
    // An older picture must not pass for this one.
    let _ = std::fs::remove_file(out);
    let look = "--backend cpu --mode pt --spp 128 --res 1200x900 --fill 0.95 --env studio_3point --no-strict --out";
    let mut args = vec!["render".as_ref(), model.as_os_str()];
    args.extend(look.split(' ').map(std::ffi::OsStr::new));
    args.push(out.as_os_str());
    let said = tool("jolteon", &args)?;
    ensure!(out.is_file(), "jolteon wrote no picture: {}", said.lines().last().unwrap_or("no message"));
    Ok(json!({ "role": "render", "path": absolute(out), "width": 1200, "height": 900 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_the_hulls() {
        // Two meshes sharing one buffer: the model and one hull (a single triangle each).
        let floats = |v: [f32; 9]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut bin = floats([9.0; 9]);
        bin.extend(floats([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
        bin.extend([0u16, 1, 2, 0].iter().flat_map(|x| x.to_le_bytes()));
        let primitive = |p: u32| json!({ "primitives": [{ "attributes": { "POSITION": p }, "indices": 2 }] });
        let doc = json!({
            "nodes": [{ "name": "lion", "mesh": 0 }, { "name": "UCX_lion_01", "mesh": 1 }],
            "meshes": [primitive(0), primitive(1)],
            "accessors": [{ "bufferView": 0, "count": 3 }, { "bufferView": 1, "count": 3, "type": "VEC3" }, { "bufferView": 2, "count": 3 }],
            "bufferViews": [{ "byteLength": 36 }, { "byteOffset": 36, "byteLength": 36 }, { "byteOffset": 72, "byteLength": 6 }],
        });
        let mut text = serde_json::to_vec(&doc).unwrap();
        text.resize(text.len().next_multiple_of(4), b' ');
        let mut glb = b"glTF".to_vec();
        glb.extend([2, 0, text.len() as u32].iter().flat_map(|x| x.to_le_bytes()));
        glb.extend(b"JSON");
        glb.extend(&text);
        glb.extend((bin.len() as u32).to_le_bytes());
        glb.extend(b"BIN\0");
        glb.extend(&bin);

        let (out, hulls, faces) = only_hulls(&glb, "cat").unwrap();
        assert_eq!((hulls, faces), (1, 1));
        let len = u32::from_le_bytes(out[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&out[20..20 + len]).unwrap();
        assert_eq!(doc["nodes"][0]["name"], "UCX_cat_01");
        assert_eq!(doc["buffers"][0]["byteLength"], 44);
        assert_eq!(out[28 + len..28 + len + 36], bin[36..72], "the hull's own corners");
        assert_eq!(u32::from_le_bytes(out[8..12].try_into().unwrap()) as usize, out.len());
        assert!(only_hulls(&glb[..40], "cat").is_err());
    }
}
