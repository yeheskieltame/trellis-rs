//! `trellis rig` and `trellis film`: a skeleton with weights and a walk for a finished model, and a video
//! of it. The skeleton, weights, files and the human walk are ours; BoneDry moves animals and
//! computes the idle, Jolteon draws the frames and ffmpeg joins them.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use trellis_mesh::glb::File;
use trellis_mesh::rig::{self, motion, write, Kind};

use crate::errors::InvalidInput;
use crate::pack::{tempfile, tool};
use crate::run::{absolute, preview_path};

#[derive(Debug, Clone, Deserialize)]
pub struct RigJob {
    /// GLB without a skeleton.
    pub input: PathBuf,
    #[serde(default)]
    pub output: Option<PathBuf>,
    /// Found from the number of legs if not given.
    #[serde(default)]
    pub kind: Option<Kind>,
    #[serde(default = "crate::pack::default_true")]
    pub motion: bool,
    #[serde(default = "crate::pack::default_true")]
    pub preview: bool,
}

fn load(path: &Path) -> Result<File> {
    if !path.is_file() {
        return Err(InvalidInput(format!("model {} does not exist", path.display())).into());
    }
    File::read(path).map_err(|e| InvalidInput(format!("{e:#}")).into())
}

pub fn rig(p: &RigJob) -> Result<Value> {
    let t0 = Instant::now();
    let invalid = |e: anyhow::Error| InvalidInput(format!("{e:#}"));
    let mut file = load(&p.input)?;
    if file.doc["skins"].as_array().is_some_and(|s| !s.is_empty()) {
        return Err(InvalidInput("the model already has a skeleton; `trellis edit` writes a copy without it".into()).into());
    }
    let output = p.output.clone().unwrap_or_else(|| p.input.with_extension("rigged.glb"));
    ensure!(absolute(&output) != absolute(&p.input), InvalidInput("the output would overwrite the input".into()));
    let model = trellis_mesh::model::Model::load(&p.input).map_err(invalid)?;
    let solid = rig::Solid::new(&model.mesh, rig::RESOLUTION);
    let skeleton = rig::find_skeleton(&solid, p.kind).map_err(invalid)?;
    let weights = rig::Weights::new(&solid, &skeleton);

    let (mut clips, mut skipped) = (Vec::new(), Vec::new());
    let wanted: &[&str] = match (p.motion, skeleton.kind) {
        (false, _) => &[],
        (true, Kind::Biped) => &["walk", "idle"],
        (true, Kind::Quadruped) => &["walk"],
    };
    for name in wanted {
        let clip = if skeleton.kind == Kind::Biped && *name == "walk" { motion::walk(&skeleton) } else { bonedry(&skeleton, name) };
        match clip {
            Ok(c) => clips.push(c),
            Err(e) => skipped.push(json!({ "step": name, "reason": format!("{e:#}") })),
        }
    }
    write::add_rig(&mut file, &skeleton, &weights, &clips)?;
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let bytes = file.save(&output)?;
    let preview = if p.preview {
        let png = preview_path(&output);
        sheet(&file, &png)?;
        Some(absolute(&png))
    } else {
        None
    };
    Ok(json!({
        "type": "result", "ok": true, "output": absolute(&output), "bytes": bytes, "preview": preview,
        "kind": skeleton.kind, "forward": skeleton.forward, "bones": skeleton.bones,
        "clips": clips.iter().map(|c| json!({ "name": c.name, "seconds": c.times.last(), "frames": c.times.len(), "travel": c.travel })).collect::<Vec<_>>(),
        "notes": skeleton.notes, "skipped": skipped,
        "timings_s": { "total": (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0 },
    }))
}

fn bonedry(skeleton: &rig::Skeleton, name: &str) -> Result<motion::Clip> {
    let (script, out) = (tempfile("rig.bd"), tempfile("rig.glb"));
    std::fs::write(&script, motion::script(skeleton))?;
    let said = tool("bonedry", &["eval".as_ref(), "--out".as_ref(), out.as_os_str(), script.as_os_str()]);
    let clip = said.and_then(|_| motion::from_bonedry(&File::read(&out)?, skeleton, name));
    let _ = (std::fs::remove_file(&script), std::fs::remove_file(&out));
    clip
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct FilmJob {
    /// GLB with clips, or a still model for a turntable.
    pub input: PathBuf,
    /// `.mp4` or `.gif`, or `.png` for one picture.
    pub output: Option<PathBuf>,
    /// Name of the clip; the first one if not given.
    pub clip: Option<String>,
    pub seconds: f32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
    /// Degrees the figure is turned at the start (0 looks into the camera), and how far it turns.
    pub from: f32,
    pub sweep: f32,
    /// 1 shows the whole figure, 4 a quarter of its height.
    pub zoom: f32,
    /// What the camera looks at: 0 the ground, 1 the top.
    pub look: f32,
}

impl Default for FilmJob {
    fn default() -> Self {
        Self {
            input: PathBuf::new(),
            output: None,
            clip: None,
            seconds: 6.0,
            fps: 30,
            width: 1080,
            height: 1350,
            from: -28.0,
            sweep: 360.0,
            zoom: 1.0,
            look: 0.5,
        }
    }
}

impl FilmJob {
    pub fn output(&self) -> PathBuf {
        self.output.clone().unwrap_or_else(|| self.input.with_extension("mp4"))
    }

    pub fn frames(&self) -> usize {
        if self.output().extension().is_some_and(|e| e == "png") {
            return 1;
        }
        ((self.seconds * self.fps as f32).round() as usize).max(1)
    }
}

pub fn film(p: &FilmJob) -> Result<Value> {
    film_watched(p, &mut |_| Ok(()))
}

/// Shows every frame to `watch` as soon as it is drawn; an error from there ends the film.
pub fn film_watched(p: &FilmJob, watch: &mut dyn FnMut(&Path) -> Result<()>) -> Result<Value> {
    let t0 = Instant::now();
    let bad = |m: String| anyhow::Error::from(InvalidInput(m));
    ensure!((0.1..=120.0).contains(&p.seconds) && (1..=60).contains(&p.fps), bad("`seconds` goes up to 120, `fps` up to 60".into()));
    ensure!(
        [p.width, p.height].iter().all(|x| (64..=3840).contains(x) && x % 2 == 0),
        bad("width and height must be even and between 64 and 3840".into())
    );
    ensure!(p.zoom >= 0.2 && p.from.is_finite() && p.sweep.is_finite() && p.look.is_finite(), bad("`zoom` must be 0.2 or more".into()));
    let file = load(&p.input)?;
    let clips = write::clip_names(&file);
    let clip = match &p.clip {
        Some(name) => Some(clips.iter().position(|c| c.0 == *name).with_context(|| {
            InvalidInput(format!("no clip named {name}; the model has {:?}", clips.iter().map(|c| &c.0).collect::<Vec<_>>()))
        })?),
        None => (!clips.is_empty()).then_some(0),
    };
    let output = p.output();
    let gif = "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4";
    let coding: &[&str] = match output.extension().and_then(|e| e.to_str()) {
        Some("mp4") => &["-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        Some("gif") => &["-vf", gif, "-loop", "0"],
        Some("png") => &[],
        _ => return Err(bad("the output must end in .mp4, .gif or .png".into())),
    };
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let (lo, hi) = trellis_mesh::model::Model::load(&p.input).map_err(|e| bad(format!("{e:#}")))?.bounds();
    let size = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max).max(1e-6);
    let dir = tempfile("film");
    std::fs::create_dir_all(&dir)?;
    let done = (|| {
        let frames = p.frames();
        let (model, script) = (dir.join("pose.glb"), dir.join("shot.jol"));
        if clip.is_none() {
            std::fs::copy(&p.input, &model)?;
        }
        for f in 0..frames {
            if let Some(c) = clip {
                write::posed(&file, c, (f as f32 / p.fps as f32) % clips[c].1.max(1e-3))?.save(&model)?;
            }
            std::fs::write(&script, shot(p, lo, hi, size, p.from + p.sweep * f as f32 / frames as f32))?;
            let png = dir.join(format!("{f:05}.png"));
            let args = ["eval", "--no-strict", "--backend", "cpu", "--out"].map(std::ffi::OsStr::new);
            let said = tool("jolteon", &[&args[..], &[png.as_os_str(), script.as_os_str()]].concat())?;
            ensure!(png.is_file(), "jolteon wrote no picture: {}", said.lines().last().unwrap_or("no message"));
            watch(&png)?;
        }
        if coding.is_empty() {
            std::fs::copy(dir.join("00000.png"), &output)?;
            return Ok(frames);
        }
        let rate = p.fps.to_string();
        let input = dir.join("%05d.png");
        let mut args: Vec<&std::ffi::OsStr> = ["-v", "error", "-y", "-framerate", &rate, "-i"].map(std::ffi::OsStr::new).to_vec();
        args.push(input.as_os_str());
        args.extend(coding.iter().map(std::ffi::OsStr::new));
        args.push(output.as_os_str());
        tool("ffmpeg", &args)?;
        Ok(frames)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    let frames = done?;
    Ok(json!({
        "type": "result", "ok": true, "output": absolute(&output), "bytes": std::fs::metadata(&output)?.len(), "frames": frames,
        "clip": clip.map(|c| &clips[c].0), "timings_s": { "total": (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0 },
    }))
}

/// Jolteon's scene for one frame. The figure turns and the camera stands still, so the light stays put.
fn shot(p: &FilmJob, lo: [f32; 3], hi: [f32; 3], size: f32, turn: f32) -> String {
    // Everything is scaled to a figure two metres tall, for which the lamps are set.
    let s = 2.0 / size;
    let (x, y, tall) = (-0.5 * (lo[0] + hi[0]) * s, 0.5 * (lo[2] + hi[2]) * s, (hi[1] - lo[1]) * s);
    let fov = 24f32;
    // The field of view is vertical; a wide figure in a narrow picture has to fit too.
    let narrow = (p.height as f32 / p.width as f32).max(1.0);
    let wide = (hi[0] - lo[0]).hypot(hi[2] - lo[2]) * s * narrow * 0.8;
    let far = tall.max(wide) * 1.22 / p.zoom / (2.0 * (fov.to_radians() * 0.5).tan());
    let at = if p.zoom > 1.0 { p.look * tall } else { 0.49 * tall };
    format!(
        r#"hero = import("pose.glb", as="hero") | scale({s}) | move({x},{y},{z}) | rot(0,0,{turn})
env("studio_soft", ev=-0.9)
studio_cyclorama(size=30, color=(0.55,0.50,0.44), rough=0.9)
area_light("key", size=(1.6,1.6), ev=3.5, temp=4800, pos=(-2.6,-2.0,3.4)) | aim(hero, az=-52, el=38, dist=4)
area_light("rim", size=(0.8,2.0), ev=3.2, temp=7500) | aim(hero, az=140, el=30, dist=4)
camera(fov={fov}, pos=(0,{back},{eye}), target=(0,0,{at}))
render(engine="fast", res=({w},{h}), spp=16, bloom=0.02)
"#,
        z = -lo[1] * s,
        back = -far,
        eye = at + 0.06 * far,
        w = p.width,
        h = p.height,
    )
}

/// Four moments of the first clip, or the model at rest.
fn sheet(file: &File, png: &Path) -> Result<()> {
    let clips = write::clip_names(file);
    let frame = tempfile("pose.glb");
    let mut panels = Vec::new();
    for k in 0..4 {
        let view = trellis_mesh::preview::PreviewOptions { size: 384, views: vec![([35.0, 90.0, 35.0, 180.0][k], 8.0)], wireframe: false };
        match clips.first() {
            Some(c) => write::posed(file, 0, c.1 * k as f32 / 4.0)?,
            None => File { doc: file.doc.clone(), bin: file.bin.clone() },
        }
        .save(&frame)?;
        panels.push(trellis_mesh::preview::render_sheet(&trellis_mesh::model::Model::load(&frame)?, &view, None)?);
    }
    let _ = std::fs::remove_file(&frame);
    let mut all = image::RgbImage::new(384 * 4, 384);
    for (k, p) in panels.iter().enumerate() {
        image::imageops::replace(&mut all, p, 384 * k as i64, 0);
    }
    all.save(png).with_context(|| format!("writing {}", png.display()))
}
