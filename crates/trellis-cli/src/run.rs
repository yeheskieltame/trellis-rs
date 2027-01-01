//! The generate and export jobs, shared by the CLI and the MCP server. Each job
//! reports progress as JSON events and returns one JSON result.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use trellis_core::imageops::Image8;
use trellis_core::pipeline::{Options, Pipeline, PipelineType, DEFAULT_FOV};
use trellis_mesh::edit::EditOptions;
use trellis_mesh::model::Model;
use trellis_mesh::preview::{preview_glb, PreviewOptions};
use trellis_mesh::{ExportOptions, VoxelOutput};

use crate::errors::InvalidInput;
use crate::setup;

fn default_seed() -> u64 {
    42
}
fn default_pipeline() -> String {
    "1024_cascade".into()
}
fn default_fov() -> f32 {
    DEFAULT_FOV
}
fn default_faces() -> usize {
    1_000_000
}
fn default_texture_size() -> u32 {
    4096
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportParams {
    #[serde(default = "default_faces")]
    pub faces: usize,
    #[serde(default = "default_texture_size")]
    pub texture_size: u32,
    #[serde(default = "default_true")]
    pub remesh: bool,
    /// Write a contact-sheet PNG next to the GLB.
    #[serde(default = "default_true")]
    pub preview: bool,
    /// Close pits and slits narrower than twice this many cells.
    #[serde(default)]
    pub close: Option<f32>,
    /// Keep polygons that can never be seen from outside.
    #[serde(default)]
    pub keep_hidden: bool,
    #[serde(default)]
    pub normal_map: bool,
    #[serde(default)]
    pub occlusion: bool,
}

impl Default for ExportParams {
    fn default() -> Self {
        Self {
            faces: default_faces(),
            texture_size: default_texture_size(),
            remesh: true,
            preview: true,
            close: None,
            keep_hidden: false,
            normal_map: false,
            occlusion: false,
        }
    }
}

impl ExportParams {
    fn check(&self) -> Result<()> {
        match self.close {
            Some(gap) if !(1.0..=8.0).contains(&gap) => Err(InvalidInput("close must be between 1 and 8 cells".into()).into()),
            Some(_) if !self.remesh => Err(InvalidInput("close is part of the remesh, leave that on".into()).into()),
            _ => Ok(()),
        }
    }
    fn options(&self) -> ExportOptions {
        ExportOptions {
            target_faces: self.faces,
            texture_size: self.texture_size,
            remesh: self.remesh,
            close: self.close,
            keep_hidden: self.keep_hidden,
            normal_map: self.normal_map,
            occlusion: self.occlusion,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenerateParams {
    pub image: PathBuf,
    /// Output `.glb` path; defaults to `<image stem>.glb` in the working directory.
    #[serde(default)]
    pub output: Option<PathBuf>,
    #[serde(default = "default_pipeline")]
    pub pipeline: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Horizontal field of view of the photo in degrees (Pixal3D only).
    #[serde(default = "default_fov")]
    pub fov: f32,
    #[serde(default)]
    pub steps: Option<usize>,
    /// Distilled shape models: about half the time (TRELLIS.2 pipelines only).
    #[serde(default)]
    pub turbo: bool,
    /// Also save the raw decoder output, to re-export later without inference.
    #[serde(default)]
    pub save_raw: Option<PathBuf>,
    #[serde(flatten)]
    pub export: ExportParams,
}

pub fn absolute(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

pub fn preview_path(glb: &Path) -> PathBuf {
    glb.with_extension("preview.png")
}

/// Rough share of the total run time of each stage, for a progress percentage.
fn stage_weights(pipeline: PipelineType, turbo: bool) -> [(&'static str, f32); 7] {
    let share = match (pipeline, turbo) {
        (PipelineType::P512, false) => [2.0, 33.0, 24.0, 0.0, 13.0, 8.0, 20.0],
        (PipelineType::P512, true) => [3.0, 47.0, 8.0, 0.0, 8.0, 11.0, 23.0],
        (_, false) => [1.0, 7.0, 5.0, 44.0, 25.0, 9.0, 9.0],
        (_, true) => [2.0, 15.0, 4.0, 16.0, 27.0, 18.0, 18.0],
    };
    let names = ["encode", "structure", "shape", "shape 1024", "texture", "decode", "export"];
    std::array::from_fn(|i| (names[i], share[i]))
}

fn percent(pipeline: PipelineType, turbo: bool, stage: &str, frac: f32) -> f32 {
    let w = stage_weights(pipeline, turbo);
    let total: f32 = w.iter().map(|x| x.1).sum();
    let mut acc = 0.0;
    for (name, weight) in w {
        if name == stage {
            return ((acc + weight * frac.clamp(0.0, 1.0)) / total * 100.0 * 10.0).round() / 10.0;
        }
        acc += weight;
    }
    0.0
}

fn export_and_preview(
    raw: &VoxelOutput,
    params: &ExportParams,
    output: &Path,
    reference: Option<&Path>,
) -> Result<(trellis_mesh::ExportStats, Option<PathBuf>)> {
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    params.check()?;
    let stats = trellis_mesh::export_glb(raw, &params.options(), output)?;
    let preview = if params.preview {
        let p = preview_path(output);
        preview_glb(output, &p, &PreviewOptions::default(), reference)?;
        Some(p)
    } else {
        None
    };
    Ok((stats, preview))
}

fn mesh_json(stats: &trellis_mesh::ExportStats) -> Value {
    json!({ "vertices": stats.vertices, "faces": stats.faces, "texture_size": stats.texture_size })
}

/// Cheap checks before queueing a job: pipeline name, input file, models.
pub fn check(p: &GenerateParams) -> Result<PipelineType> {
    let pipeline: PipelineType = p.pipeline.parse().map_err(|e: anyhow::Error| InvalidInput(e.to_string()))?;
    if !(1.0..=150.0).contains(&p.fov) {
        return Err(InvalidInput(format!("fov must be between 1 and 150 degrees, not {}", p.fov)).into());
    }
    if !p.image.is_file() {
        return Err(InvalidInput(format!("input image {} does not exist", p.image.display())).into());
    }
    if p.turbo && pipeline == PipelineType::Pixal3d {
        return Err(InvalidInput("turbo works with the pipelines 1024_cascade and 512, not with pixal3d".into()).into());
    }
    if let Some(m) = setup::missing(pipeline, p.turbo).first() {
        return Err(trellis_core::hub::ModelMissing { repo: m.repo.into(), file: m.file.into() }.into());
    }
    Ok(pipeline)
}

pub fn generate(p: &GenerateParams, emit: &mut dyn FnMut(Value)) -> Result<Value> {
    let t0 = Instant::now();
    let pipeline = check(p)?;
    p.export.check()?;
    let img = Image8::open(&p.image).map_err(|e| InvalidInput(format!("{e:#}")))?;
    let output = p
        .output
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("{}.glb", p.image.file_stem().and_then(|s| s.to_str()).unwrap_or("output"))));

    let elapsed = |t0: &Instant| (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0;
    emit(json!({ "type": "progress", "stage": "encode", "percent": 0.0, "elapsed_s": 0.0 }));
    let opts = Options { seed: p.seed, steps: p.steps, turbo: p.turbo, pipeline_type: pipeline, fov: p.fov, ..Default::default() };
    let pipe = Pipeline::new(opts)?;
    let generated = pipe.run(&img, &mut |stage, i, n| {
        emit(json!({
            "type": "progress", "stage": stage, "step": i, "steps": n,
            "percent": percent(pipeline, p.turbo, stage, i as f32 / n.max(1) as f32),
            "elapsed_s": elapsed(&t0),
        }));
    })?;
    let inference_s = elapsed(&t0);
    let raw = VoxelOutput {
        resolution: generated.resolution,
        coords: generated.coords,
        vertices: generated.fields.vertices,
        intersected: generated.fields.intersected,
        quad_lerp: generated.fields.quad_lerp,
        attrs: generated.attrs,
        y_up: generated.y_up,
    };
    if let Some(path) = &p.save_raw {
        raw.save(path)?;
    }
    emit(json!({ "type": "progress", "stage": "export", "percent": percent(pipeline, p.turbo, "export", 0.0), "elapsed_s": inference_s }));
    let (stats, preview) = export_and_preview(&raw, &p.export, &output, Some(&p.image))?;
    Ok(json!({
        "type": "result",
        "ok": true,
        "glb": absolute(&output),
        "preview": preview.as_deref().map(absolute),
        "raw": p.save_raw.as_deref().map(absolute),
        "glb_bytes": stats.glb_bytes,
        "mesh": mesh_json(&stats),
        "voxels": raw.len(),
        "resolution": raw.resolution,
        "params": {
            "image": absolute(&p.image), "pipeline": p.pipeline, "seed": p.seed, "steps": p.steps, "turbo": p.turbo,
            "faces": p.export.faces, "texture_size": p.export.texture_size, "remesh": p.export.remesh,
        },
        "timings_s": { "inference": inference_s, "export": ((elapsed(&t0) - inference_s) * 10.0).round() / 10.0, "total": elapsed(&t0) },
    }))
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExportJob {
    pub raw: PathBuf,
    #[serde(default)]
    pub output: Option<PathBuf>,
    #[serde(flatten)]
    pub export: ExportParams,
}

pub fn export(p: &ExportJob) -> Result<Value> {
    let t0 = Instant::now();
    if !p.raw.exists() {
        return Err(InvalidInput(format!("raw voxel file {} does not exist", p.raw.display())).into());
    }
    let raw = VoxelOutput::load(&p.raw).map_err(|e| InvalidInput(format!("{e:#}")))?;
    let output = p.output.clone().unwrap_or_else(|| p.raw.with_extension("glb"));
    let (stats, preview) = export_and_preview(&raw, &p.export, &output, None)?;
    Ok(json!({
        "type": "result", "ok": true,
        "glb": absolute(&output), "preview": preview.as_deref().map(absolute), "glb_bytes": stats.glb_bytes,
        "mesh": mesh_json(&stats),
        "timings_s": { "total": (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0 },
    }))
}

#[derive(Debug, Clone, Deserialize)]
pub struct EditJob {
    /// GLB, OBJ or STL.
    pub input: PathBuf,
    #[serde(default)]
    pub output: Option<PathBuf>,
    #[serde(default = "default_true")]
    pub preview: bool,
    #[serde(default)]
    pub options: EditOptions,
}

fn load_model(path: &Path) -> Result<Model> {
    if !path.is_file() {
        return Err(InvalidInput(format!("model {} does not exist", path.display())).into());
    }
    Model::load(path).map_err(|e| InvalidInput(format!("{e:#}")).into())
}

pub fn edit(p: &EditJob) -> Result<Value> {
    let t0 = Instant::now();
    p.options.validate().map_err(|e| InvalidInput(e.to_string()))?;
    let output = p.output.clone().unwrap_or_else(|| p.input.with_extension("edit.glb"));
    if !matches!(output.extension().and_then(|e| e.to_str()), Some("glb" | "obj" | "stl")) {
        return Err(InvalidInput(format!("cannot write {}: the output must be .glb, .obj or .stl", output.display())).into());
    }
    let model = load_model(&p.input)?;
    let (faces, vertices) = (model.mesh.faces.len(), model.mesh.vertices.len());
    let dropped = model.dropped.clone();
    let out = trellis_mesh::edit::edit_with(model, &p.options, &crate::quads::lay_out)?;
    let mut files = Vec::new();
    for (level, asset) in out.assets.iter().enumerate() {
        let path = trellis_mesh::edit::lod_path(&output, level);
        let bytes = asset.save(&path)?;
        let mut file =
            json!({ "path": absolute(&path), "faces": asset.mesh.faces.len(), "vertices": asset.mesh.vertices.len(), "bytes": bytes });
        if let Some(q) = out.quads.get(level) {
            file["quads"] = serde_json::to_value(q)?;
        }
        files.push(file);
    }
    let preview = if p.preview {
        let png = preview_path(&output);
        preview_glb(&output, &png, &PreviewOptions::default(), None)?;
        Some(png)
    } else {
        None
    };
    Ok(json!({
        "type": "result", "ok": true,
        "output": absolute(&output), "preview": preview.as_deref().map(absolute),
        "before": { "faces": faces, "vertices": vertices },
        "after": out.after, "files": files, "steps": out.steps, "not_supported": dropped,
        "timings_s": { "total": (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0 },
    }))
}

pub fn inspect(input: &Path) -> Result<Value> {
    let report = trellis_mesh::edit::inspect(load_model(input)?);
    let mut v = serde_json::to_value(report)?;
    v["type"] = json!("result");
    v["ok"] = json!(true);
    v["input"] = json!(absolute(input));
    v["bytes"] = json!(std::fs::metadata(input)?.len());
    Ok(v)
}

pub fn sculpt(input: &Path, output: Option<PathBuf>, preview: bool) -> Result<Value> {
    use trellis_mesh::sculpt;
    let t0 = Instant::now();
    let invalid = |e: anyhow::Error| InvalidInput(format!("{}: {e:#}", input.display()));
    let text = std::fs::read(input).map_err(|e| invalid(e.into()))?;
    let plan: sculpt::Sculpture = serde_json::from_slice(&text).map_err(|e| invalid(e.into()))?;
    let done = sculpt::sculpt(&plan).map_err(invalid)?;
    let output = output.unwrap_or_else(|| input.with_extension("glb"));
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let bytes = sculpt::save(&plan, &done, &output)?;
    let png = preview_path(&output);
    if preview {
        preview_glb(&output, &png, &PreviewOptions::default(), None)?;
    }
    let parts = done.iter().map(|d| {
        let r = trellis_mesh::clean::report(&d.mesh);
        json!({ "name": d.name, "faces": r.faces, "watertight": r.watertight })
    });
    Ok(json!({
        "type": "result", "ok": true, "output": absolute(&output), "bytes": bytes,
        "preview": preview.then(|| absolute(&png)), "parts": parts.collect::<Vec<_>>(),
        "timings_s": { "total": (t0.elapsed().as_secs_f32() * 100.0).round() / 100.0 },
    }))
}

#[derive(Debug, Clone, Deserialize)]
pub struct CarveJob {
    #[serde(default)]
    pub output: Option<PathBuf>,
    #[serde(flatten)]
    pub carve: trellis_mesh::carve::Carve,
}

pub fn carve(job: &CarveJob, preview: bool) -> Result<Value> {
    let t0 = Instant::now();
    let c = &job.carve;
    for p in [Some(&c.front), c.left.as_ref(), c.right.as_ref(), c.back.as_ref()].into_iter().flatten() {
        if !p.is_file() {
            return Err(InvalidInput(format!("picture {} does not exist", p.display())).into());
        }
    }
    let output = job.output.clone().unwrap_or_else(|| c.front.with_extension("glb"));
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let (bytes, faces, seen) = trellis_mesh::carve::carve(c, &output).map_err(|e| InvalidInput(format!("{e:#}")))?;
    let png = preview_path(&output);
    if preview {
        preview_glb(&output, &png, &PreviewOptions::default(), Some(&c.front))?;
    }
    Ok(json!({
        "type": "result", "ok": true, "output": absolute(&output), "bytes": bytes, "faces": faces,
        "seen": (seen * 100.0).round() / 100.0, "preview": preview.then(|| absolute(&png)),
        "timings_s": { "total": (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0 },
    }))
}

pub fn paint(plan: &Path, output: Option<PathBuf>, preview: bool) -> Result<Value> {
    let t0 = Instant::now();
    let invalid = |e: anyhow::Error| InvalidInput(format!("{}: {e:#}", plan.display()));
    let text = std::fs::read(plan).map_err(|e| invalid(e.into()))?;
    let job = serde_json::from_slice(&text).map_err(|e| invalid(e.into()))?;
    let output = output.unwrap_or_else(|| plan.with_extension("glb"));
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let base = plan.parent().unwrap_or(Path::new("."));
    let (bytes, faces, seen) = trellis_mesh::paint::paint(&job, base, &output).map_err(invalid)?;
    let png = preview_path(&output);
    if preview {
        preview_glb(&output, &png, &PreviewOptions::default(), None)?;
    }
    Ok(json!({
        "type": "result", "ok": true, "output": absolute(&output), "bytes": bytes, "faces": faces,
        "seen": (seen * 100.0).round() / 100.0, "preview": preview.then(|| absolute(&png)),
        "timings_s": { "total": (t0.elapsed().as_secs_f32() * 10.0).round() / 10.0 },
    }))
}
