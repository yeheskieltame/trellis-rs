//! Model Context Protocol server on stdio (newline-delimited JSON-RPC 2.0).
//!
//! Generation takes minutes, longer than most MCP clients wait for one tool
//! call, so long work runs as jobs on one worker thread (the GPU runs one job at
//! a time): `generate_3d` returns a job id, `get_job` waits up to
//! `wait_seconds` and returns the status, with a preview image once done.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use base64::Engine;
use serde_json::{json, Value};

use crate::errors;
use crate::pack::{self, PackJob};
use crate::rig::{self, FilmJob, RigJob};
use crate::run::{self, EditJob, ExportJob, GenerateParams};
use crate::setup;

const MAX_WAIT_S: u64 = 55;

/// The whole contract for agents, the same text as the skill.
pub const GUIDE: &str = include_str!("../../../skills/trellis-3d/SKILL.md");

const INSTRUCTIONS: &str = "\
TRELLIS.2 image-to-3D on this Mac. Turn one image (photo or render of a single object; any background) \
into a textured PBR .glb. Workflow: call check_setup once; if models are missing call download_models \
(about 15 GB, one time). Then generate_3d -> job_id, and call get_job with wait_seconds=55 until status is \
done or failed. A finished job returns the .glb path and a preview image (input + 4 views) so you can check \
the result. Typical time on an M5: 6 minutes for pipeline 1024_cascade (default, most detail), 75 s for \
pipeline 512. Jobs run one at a time; extra jobs queue. Any GLB, OBJ or STL (generated or not) can then be \
improved in seconds: inspect_model lists what is wrong with it and which option fixes it, edit_model repairs, \
reduces polygons, bakes normal maps, makes levels of detail, remeshes, smooths, mirrors and resizes. \
pack_model does the whole finish for a game in one call: light model with normal map, levels of detail, \
collision hulls and a beauty render in one folder. rig_model gives a standing figure a skeleton, weights and a \
walk, film_model makes a video of it. carve_model makes a model from a front and a side \
picture in about a second without any AI model. Without a photo a character can be built from text: sculpt_model turns a \
JSON list of soft shapes into heads, hands and hair, paint_model colours models from drawn views. \
read_guide returns the full guide: which tool for which job, JSON formats of sculpt_model and paint_model, errors.";

#[derive(Clone)]
enum Work {
    Generate(GenerateParams),
    Export(ExportJob),
    Edit(EditJob),
    Pack(PackJob),
    Rig(RigJob),
    Film(FilmJob),
    Sculpt { input: PathBuf, output: Option<PathBuf> },
    Paint { input: PathBuf, output: Option<PathBuf> },
    Carve(run::CarveJob),
    Setup { turbo: bool },
}

#[derive(Clone)]
struct Job {
    id: String,
    kind: &'static str,
    status: &'static str,
    progress: Value,
    result: Value,
    created: Instant,
}

impl Job {
    fn to_json(&self) -> Value {
        json!({
            "job_id": self.id, "kind": self.kind, "status": self.status,
            "progress": self.progress, "result": self.result,
            "age_s": self.created.elapsed().as_secs(),
        })
    }
}

#[derive(Default)]
struct Jobs {
    map: Mutex<(u64, HashMap<String, Job>)>,
    changed: Condvar,
}

impl Jobs {
    fn update(&self, id: &str, f: impl FnOnce(&mut Job)) {
        let mut g = self.map.lock().unwrap();
        if let Some(j) = g.1.get_mut(id) {
            f(j);
        }
        self.changed.notify_all();
    }

    /// Waits until the job finishes or `wait` passes.
    fn wait(&self, id: &str, wait: Duration) -> Option<Job> {
        let deadline = Instant::now() + wait;
        let mut g = self.map.lock().unwrap();
        loop {
            let job = g.1.get(id)?.clone();
            let now = Instant::now();
            if matches!(job.status, "done" | "failed") || now >= deadline {
                return Some(job);
            }
            g = self.changed.wait_timeout(g, deadline - now).unwrap().0;
        }
    }
}

struct Server {
    jobs: Arc<Jobs>,
    queue: mpsc::Sender<(String, Work)>,
    out: Mutex<std::io::Stdout>,
}

fn worker(jobs: Arc<Jobs>, rx: mpsc::Receiver<(String, Work)>) {
    for (id, work) in rx {
        jobs.update(&id, |j| j.status = "running");
        let progress_jobs = jobs.clone();
        let pid = id.clone();
        let mut emit = move |e: Value| progress_jobs.update(&pid, |j| j.progress = e);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &work {
            Work::Generate(p) => run::generate(p, &mut emit),
            Work::Export(p) => run::export(p),
            Work::Edit(p) => run::edit(p),
            Work::Pack(p) => pack::pack(p),
            Work::Rig(p) => rig::rig(p),
            Work::Film(p) => rig::film(p),
            Work::Sculpt { input, output } => run::sculpt(input, output.clone(), true),
            Work::Carve(p) => run::carve(p, true),
            Work::Paint { input, output } => run::paint(input, output.clone(), true),
            Work::Setup { turbo } => setup_all(*turbo, &mut emit),
        }));
        let (status, result) = match outcome {
            Ok(Ok(v)) => ("done", v),
            Ok(Err(e)) => ("failed", errors::classify(&e).to_json()),
            Err(p) => ("failed", errors::from_panic(p).to_json()),
        };
        jobs.update(&id, |j| {
            j.status = status;
            j.result = result;
        });
    }
}

fn setup_all(turbo: bool, emit: &mut dyn FnMut(Value)) -> Result<Value> {
    for _ in 0..3 {
        let todo: Vec<_> = setup::status(None, turbo).into_iter().filter(|(_, p)| p.is_none()).map(|(m, _)| m).collect();
        if todo.is_empty() {
            break;
        }
        for m in todo {
            setup::download(&m, &mut |done, total| {
                emit(json!({ "type": "download", "repo": m.repo, "file": m.file, "bytes": done, "total_bytes": total }))
            })?;
        }
    }
    Ok(setup::doctor())
}

fn schema_generate() -> Value {
    json!({
        "type": "object",
        "properties": {
            "image": { "type": "string", "description": "Absolute path of the input image (PNG/JPEG/WebP). Transparent PNGs skip background removal." },
            "output": { "type": "string", "description": "Absolute path of the .glb to write (default: <image stem>.glb in the server's working directory)." },
            "pipeline": { "type": "string", "enum": ["1024_cascade", "512", "pixal3d"], "default": "1024_cascade", "description": "1024_cascade: original default, most detail (~6 min on M5). 512: ~75 s. pixal3d: follows the photo more closely; needs `trellis setup --pipeline pixal3d` (22 GB)." },
            "fov": { "type": "number", "default": trellis_core::pipeline::DEFAULT_FOV, "description": "Horizontal field of view of the photo in degrees, only for pixal3d: about 65 for a phone, 30 to 40 for a product shot." },
            "seed": { "type": "integer", "default": 42 },
            "steps": { "type": "integer", "description": "Sampling steps per stage (default 12)." },
            "turbo": { "type": "boolean", "default": false, "description": "Distilled shape models: about half the time. As good at 512, very fine detail gets softer at 1024. Needs download_models with turbo once (5 GB). Not for pixal3d." },
            "faces": { "type": "integer", "default": 1000000, "description": "Target face count of the final mesh." },
            "texture_size": { "type": "integer", "default": 4096 },
            "remesh": { "type": "boolean", "default": true },
            "preview": { "type": "boolean", "default": true, "description": "Write <output>.preview.png." },
            "close": { "type": "number", "minimum": 1, "maximum": 8, "description": "Close pits and slits up to about twice this many cells wide; 3 suits hair, fur and feathers. Fine creases get shallower." },
            "keep_hidden": { "type": "boolean", "default": false, "description": "Keep polygons that can never be seen from outside." },
            "normal_map": { "type": "boolean", "default": false, "description": "Bake detail lost in simplification into a normal map; use it below ~200000 faces." },
            "occlusion": { "type": "boolean", "default": false, "description": "Bake ambient occlusion." },
            "save_raw": { "type": "string", "description": "Also save the raw voxel output here, for export_glb without inference." },
            "wait_seconds": { "type": "integer", "default": 0, "maximum": MAX_WAIT_S, "description": "Block up to this long for the job before returning." }
        },
        "required": ["image"],
        "additionalProperties": false
    })
}

fn schema_edit() -> Value {
    json!({
        "type": "object",
        "properties": {
            "input": { "type": "string", "description": "Absolute path of the model (.glb, .obj, .stl)." },
            "output": { "type": "string", "description": "Absolute path to write: .glb, .obj or .stl (default: <input>.edit.glb). STL is written for slicers: millimetres, Z up." },
            "faces": { "type": "integer", "description": "Target triangle count." },
            "lods": { "type": "integer", "default": 0, "description": "Extra files <output>_lod1, _lod2, ... with half the triangles each." },
            "normal_map": { "type": "boolean", "default": false, "description": "Bake the source's detail into a normal map, so a light mesh keeps its look." },
            "occlusion": { "type": "boolean", "default": false, "description": "Bake ambient occlusion." },
            "texture_size": { "type": "integer", "description": "Default: as the source." },
            "remove_hidden": { "type": "boolean", "default": false, "description": "Remove polygons that can never be seen from outside. Opens the surface: not for printing or a figure that will move." },
            "fill_holes": { "type": "number", "description": "Close holes with a perimeter up to this share of the model's size, e.g. 0.1." },
            "remesh": { "type": "integer", "enum": [32, 64, 128, 256, 512, 1024], "description": "Rebuild as one closed skin on a grid of this many cells." },
            "smooth": { "type": "integer", "default": 0, "description": "Smoothing passes." },
            "mirror": { "type": "string", "enum": ["x", "y", "z", "-x", "-y", "-z"], "description": "Mirror the half on this side onto the other. Y is up." },
            "smooth_angle": { "type": "number", "default": 180, "description": "Edges sharper than this many degrees are shaded hard." },
            "keep_parts": { "type": "integer", "description": "Keep only the N largest separate parts, counted after a remesh." },
            "quads": { "type": "integer", "minimum": 100, "maximum": 20000, "description": "Rebuild the surface from about this many quads that follow the shape, for editing, subdividing and animating (not together with faces). OBJ holds them as quads, GLB as pairs of triangles. Needs `cargo xtask tools`." },
            "min_part": { "type": "number", "default": 0.0001, "description": "Parts with less than this share of the surface are removed." },
            "size": { "type": "number", "description": "Scale so the longest side has this length in metres." },
            "ground": { "type": "boolean", "default": false, "description": "Move the origin to the centre of the base." },
            "clean": { "type": "boolean", "default": true },
            "preview": { "type": "boolean", "default": true },
            "wait_seconds": { "type": "integer", "default": MAX_WAIT_S, "maximum": MAX_WAIT_S }
        },
        "required": ["input"], "additionalProperties": false
    })
}

/// The options of `edit_model`, without the ones `pack` decides itself.
fn schema_pack() -> Value {
    let mut s = schema_edit();
    let p = s["properties"].as_object_mut().unwrap();
    for k in ["output", "normal_map", "remove_hidden", "ground"] {
        p.remove(k);
    }
    p["faces"]["default"] = json!(pack::DEFAULT_FACES);
    p["lods"]["default"] = json!(pack::DEFAULT_LODS);
    p.insert(
        "output_dir".into(),
        json!({ "type": "string", "description": "Absolute path of the folder to write (default: <input>.pack)." }),
    );
    p.insert("hulls".into(), json!({ "type": "integer", "default": pack::DEFAULT_HULLS, "minimum": 0, "maximum": 64, "description": "Most convex pieces for collision, 0 for none. Needs hullyeah." }));
    p.insert("render".into(), json!({ "type": "boolean", "default": true, "description": "Beauty render. Needs jolteon." }));
    s
}

fn tools() -> Value {
    let path = |about: &str| json!({ "type": "string", "description": about });
    let wait = json!({ "type": "integer", "minimum": 0, "maximum": MAX_WAIT_S, "default": MAX_WAIT_S });
    let plan = |about: &str| {
        json!({ "type": "object", "properties": {
            "input": path(about), "output": path("Absolute path of the .glb to write (default: <input>.glb)."), "wait_seconds": wait
        }, "required": ["input"], "additionalProperties": false })
    };
    json!([
        {
            "name": "generate_3d",
            "description": "Start turning one image of an object into a textured PBR 3D model (.glb). Returns a job id; poll get_job.",
            "inputSchema": schema_generate(),
        },
        {
            "name": "get_job",
            "description": "Status of a job (queued, running, done, failed) with progress. Waits up to wait_seconds for it to finish. A done generate job includes the .glb path and a preview image.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": { "type": "string" },
                    "wait_seconds": { "type": "integer", "default": MAX_WAIT_S, "maximum": MAX_WAIT_S }
                },
                "required": ["job_id"], "additionalProperties": false
            }
        },
        {
            "name": "list_jobs",
            "description": "All jobs of this server session.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "preview_glb",
            "description": "Render any .glb, .obj or .stl to an image (4 views, optionally next to a reference image) to inspect it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "glb": { "type": "string", "description": "Absolute path of the .glb." },
                    "reference": { "type": "string", "description": "Optional image shown in the first panel." },
                    "size": { "type": "integer", "default": 384, "description": "Pixels per view." },
                    "wireframe": { "type": "boolean", "default": false, "description": "Draw the polygon edges instead of the textures." }
                },
                "required": ["glb"], "additionalProperties": false
            }
        },
        {
            "name": "export_glb",
            "description": "Re-export a .glb from a raw voxel file saved with save_raw (no inference, ~25 s), e.g. with fewer faces or a smaller texture. Returns a job id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raw": { "type": "string" }, "output": { "type": "string" },
                    "faces": { "type": "integer", "default": 1000000 }, "texture_size": { "type": "integer", "default": 4096 },
                    "remesh": { "type": "boolean", "default": true }, "preview": { "type": "boolean", "default": true },
                    "close": { "type": "number", "minimum": 1, "maximum": 8 },
                    "keep_hidden": { "type": "boolean", "default": false }, "normal_map": { "type": "boolean", "default": false },
                    "occlusion": { "type": "boolean", "default": false },
                    "wait_seconds": { "type": "integer", "default": 0, "maximum": MAX_WAIT_S }
                },
                "required": ["raw"], "additionalProperties": false
            }
        },
        {
            "name": "inspect_model",
            "description": "Measure a .glb, .obj or .stl: triangles, parts, holes, non-manifold, broken and never-visible faces, UV use, size, skeleton and clips, and advice on what to fix with which edit_model option.",
            "inputSchema": {
                "type": "object",
                "properties": { "input": { "type": "string", "description": "Absolute path of the model." } },
                "required": ["input"], "additionalProperties": false
            }
        },
        {
            "name": "edit_model",
            "description": "Clean up and optimise a .glb, .obj or .stl. Always repairs it (unless clean is false) and, when textured, bakes the look onto the new mesh. Returns a job id; most edits finish within the default wait.",
            "inputSchema": schema_edit(),
        },
        {
            "name": "pack_model",
            "description": "Turn any .glb, .obj or .stl into a folder a game can use: cleaned model with normal map, levels of detail, UCX_ collision hulls, beauty render and asset.json. A rigged .glb is also copied in unchanged as <name>.animated.glb, because the cleaned model has no skeleton. Steps whose tool is missing are listed in `skipped`. Returns a job id; usually finishes within the default wait.",
            "inputSchema": schema_pack(),
        },
        {
            "name": "rig_model",
            "description": "Give a standing figure (.glb, two or four legs) a skeleton found from its shape, skin weights and clips: walk and idle for people, a trot for animals (idle and trot need bonedry). `travel` of a clip is how far to move the figure per loop. Textures stay untouched.",
            "inputSchema": { "type": "object", "properties": {
                "input": path("Absolute path of the .glb."),
                "output": path("Absolute path of the .glb to write (default: <input>.rigged.glb)."),
                "kind": { "type": "string", "enum": ["biped", "quadruped"], "description": "Only if the shape misleads." },
                "motion": { "type": "boolean", "default": true },
                "wait_seconds": wait.clone()
            }, "required": ["input"], "additionalProperties": false }
        },
        {
            "name": "film_model",
            "description": "Film a rigged .glb (or a still one) in a studio while it turns, to .mp4 or .gif, or draw one picture as .png. CPU only, about 0.7 s per frame. Needs jolteon and ffmpeg.",
            "inputSchema": { "type": "object", "properties": {
                "input": path("Absolute path of the .glb."),
                "output": path("Absolute path of the .mp4, .gif or .png (default: <input>.mp4)."),
                "clip": { "type": "string", "description": "Clip to play (default: the first)." },
                "seconds": { "type": "number", "default": 6 }, "fps": { "type": "integer", "default": 30 },
                "width": { "type": "integer", "default": 1080 }, "height": { "type": "integer", "default": 1350 },
                "from": { "type": "number", "default": -28, "description": "Degrees turned at the start; 0 looks into the camera." },
                "sweep": { "type": "number", "default": 360, "description": "Degrees it turns until the end." },
                "zoom": { "type": "number", "default": 1, "description": "1 shows the whole figure, 4 a quarter of its height." },
                "look": { "type": "number", "default": 0.5, "description": "Height looked at when zoomed in: 0 ground, 1 top." },
                "wait_seconds": wait.clone()
            }, "required": ["input"], "additionalProperties": false }
        },
        {
            "name": "sculpt_model",
            "description": "Build organic shapes from a JSON file: balls and paths that melt into closed surfaces, one part per material. Call read_guide for the format.",
            "inputSchema": plan("Absolute path of the .json that describes the shapes.")
        },
        {
            "name": "paint_model",
            "description": "Colour models from pictures of their front, sides and back, as a JSON file describes: base colour, roughness and normal map. Call read_guide for the format.",
            "inputSchema": plan("Absolute path of the .json with models, pictures and textures.")
        },
        {
            "name": "carve_model",
            "description": "Make a coloured .glb from pictures without any AI model, in seconds on the CPU: the outlines from the front and the side cut the shape, the pictures paint it. Needs no download. Pictures: transparent or plain light background, taken straight on, the whole object at the same height in each. A front picture alone gives a rounded relief, front and side a full shape. Hollows no outline shows stay filled: use generate_3d or sculpt_model for those.",
            "inputSchema": { "type": "object", "properties": {
                "front": path("Absolute path of the picture from the front."),
                "left": path("Its left side: a figure looks to the left in this picture."),
                "right": path("Its right side: a figure looks to the right in this picture. One side is enough."),
                "back": path("The picture from behind. Without it the front shows through."),
                "output": path("Absolute path of the .glb to write (default: <front>.glb)."),
                "height": { "type": "number", "default": 1, "description": "Metres." },
                "depth": { "type": "number", "description": "Without a side picture: depth as a share of the width (default: as deep as the outline is round)." },
                "square": { "type": "number", "default": 0, "minimum": 0, "maximum": 1, "description": "0 rounds the shape between the outlines, 1 keeps it square as a box." },
                "faces": { "type": "integer", "default": 20000 }, "texture_size": { "type": "integer", "default": 2048 },
                "wait_seconds": wait.clone()
            }, "required": ["front"], "additionalProperties": false }
        },
        {
            "name": "read_guide",
            "description": "The full guide to these tools (Markdown): which one for which job, the JSON formats of sculpt_model and paint_model, results, errors, and the companion tools.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "check_setup",
            "description": "Machine info and which model files are downloaded; `ready` tells which pipelines can run.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "download_models",
            "description": "Download all missing model files (about 15 GB the first time) into the Hugging Face cache. Returns a job id. DINOv3 is gated: a human must accept its license on huggingface.co and log in (`hf auth login`) first.",
            "inputSchema": { "type": "object", "properties": {
                "turbo": { "type": "boolean", "default": false, "description": "Get the fast shape models for generate_3d with turbo instead of the original ones." }
            }, "additionalProperties": false }
        }
    ])
}

fn text_result(v: &Value, is_error: bool) -> Value {
    json!({ "content": [{ "type": "text", "text": serde_json::to_string_pretty(v).unwrap_or_default() }], "structuredContent": v, "isError": is_error })
}

fn png_content(img: &image::RgbImage) -> Result<Value> {
    let mut bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)?;
    Ok(json!({ "type": "image", "data": base64::engine::general_purpose::STANDARD.encode(bytes), "mimeType": "image/png" }))
}

fn render_preview(glb: &std::path::Path, reference: Option<&std::path::Path>, size: u32, wireframe: bool) -> Result<image::RgbImage> {
    let scene = trellis_mesh::model::Model::load(glb)?;
    let reference = reference.map(image::open).transpose().context("opening the reference image")?;
    trellis_mesh::preview::render_sheet(
        &scene,
        &trellis_mesh::preview::PreviewOptions { size, wireframe, ..Default::default() },
        reference.as_ref(),
    )
}

fn wait_arg(args: &Value, default: u64) -> Duration {
    Duration::from_secs(args["wait_seconds"].as_u64().unwrap_or(default).min(MAX_WAIT_S))
}

/// Job fields stay at the top, everything else is an edit option.
fn with_options(mut params: Value, fields: &[&str]) -> Value {
    let mut job = serde_json::Map::new();
    if let Some(o) = params.as_object_mut() {
        for k in fields {
            if let Some(v) = o.remove(*k) {
                job.insert((*k).into(), v);
            }
        }
    }
    job.insert("options".into(), params);
    Value::Object(job)
}

impl Server {
    fn submit(&self, kind: &'static str, work: Work) -> String {
        let id = {
            let mut g = self.jobs.map.lock().unwrap();
            g.0 += 1;
            let id = format!("job-{}", g.0);
            g.1.insert(
                id.clone(),
                Job { id: id.clone(), kind, status: "queued", progress: Value::Null, result: Value::Null, created: Instant::now() },
            );
            id
        };
        let _ = self.queue.send((id.clone(), work));
        id
    }

    fn job_response(&self, job: &Job) -> Result<Value> {
        let mut v = text_result(&job.to_json(), job.status == "failed");
        if job.status == "running" || job.status == "queued" {
            v["content"].as_array_mut().unwrap().push(json!({
                "type": "text",
                "text": format!("Not finished yet. Call get_job with job_id \"{}\" and wait_seconds {MAX_WAIT_S} again.", job.id),
            }));
        }
        if job.status == "done" && job.kind != "setup" {
            if let Some(glb) = job.result["glb"].as_str().or(job.result["output"].as_str()) {
                let reference = job.result["params"]["image"].as_str().map(std::path::Path::new);
                match render_preview(std::path::Path::new(glb), reference, 256, false) {
                    Ok(img) => v["content"].as_array_mut().unwrap().push(png_content(&img)?),
                    Err(e) => tracing::warn!("preview failed: {e:#}"),
                }
            }
        }
        Ok(v)
    }

    fn start_job(&self, kind: &'static str, work: Work, args: &Value) -> Result<Value> {
        let id = self.submit(kind, work);
        // Edits take seconds, the rest minutes.
        let wait = if matches!(kind, "edit" | "pack" | "rig" | "film" | "sculpt" | "paint" | "carve") { MAX_WAIT_S } else { 0 };
        let job = self.jobs.wait(&id, wait_arg(args, wait)).context("job vanished")?;
        self.job_response(&job)
    }

    fn call_tool(&self, name: &str, args: Value) -> Result<Value> {
        let tools = tools();
        let tool = tools.as_array().unwrap().iter().find(|t| t["name"] == name);
        let tool = tool.ok_or_else(|| errors::InvalidInput(format!("unknown tool {name}")))?;
        let props = tool["inputSchema"]["properties"].as_object().unwrap();
        if let Some(obj) = args.as_object() {
            if let Some(bad) = obj.keys().find(|k| !props.contains_key(*k)) {
                let valid: Vec<&String> = props.keys().collect();
                return Err(errors::InvalidInput(format!("unknown argument `{bad}` for {name}; valid arguments: {valid:?}")).into());
            }
        }
        for req in tool["inputSchema"]["required"].as_array().into_iter().flatten() {
            let key = req.as_str().unwrap();
            if args.get(key).is_none_or(|v| v.is_null()) {
                return Err(errors::InvalidInput(format!("missing required argument `{key}` for {name}")).into());
            }
        }
        let mut params = args.clone();
        if let Some(o) = params.as_object_mut() {
            o.remove("wait_seconds");
        }
        let invalid = |e: serde_json::Error| errors::InvalidInput(format!("invalid arguments: {e}"));
        match name {
            "generate_3d" => {
                let p: GenerateParams = serde_json::from_value(params).map_err(invalid)?;
                run::check(&p)?;
                self.start_job("generate", Work::Generate(p), &args)
            }
            "export_glb" => {
                let p: ExportJob = serde_json::from_value(params).map_err(invalid)?;
                self.start_job("export", Work::Export(p), &args)
            }
            "edit_model" => {
                let p: EditJob = serde_json::from_value(with_options(params, &["input", "output", "preview"])).map_err(invalid)?;
                p.options.validate().map_err(|e| errors::InvalidInput(e.to_string()))?;
                self.start_job("edit", Work::Edit(p), &args)
            }
            "pack_model" => {
                if params["lods"].is_null() {
                    params["lods"] = json!(pack::DEFAULT_LODS);
                }
                let fields = ["input", "output_dir", "hulls", "render", "preview"];
                let p: PackJob = serde_json::from_value(with_options(params, &fields)).map_err(invalid)?;
                pack::check(&p)?;
                self.start_job("pack", Work::Pack(p), &args)
            }
            "rig_model" | "film_model" | "sculpt_model" | "paint_model" | "carve_model" => {
                if let Some(p) = params.as_object_mut() {
                    p.remove("wait_seconds");
                }
                let work = match name {
                    "rig_model" => Work::Rig(serde_json::from_value(params).map_err(invalid)?),
                    "carve_model" => Work::Carve(serde_json::from_value(params).map_err(invalid)?),
                    "film_model" => Work::Film(serde_json::from_value(params).map_err(invalid)?),
                    _ => {
                        let output = params["output"].as_str().map(PathBuf::from);
                        let input = PathBuf::from(params["input"].as_str().context("input is required")?);
                        if name == "sculpt_model" {
                            Work::Sculpt { input, output }
                        } else {
                            Work::Paint { input, output }
                        }
                    }
                };
                let kind = match &work {
                    Work::Rig(_) => "rig",
                    Work::Film(_) => "film",
                    Work::Carve(_) => "carve",
                    Work::Sculpt { .. } => "sculpt",
                    _ => "paint",
                };
                self.start_job(kind, work, &args)
            }
            "inspect_model" => {
                let input = args["input"].as_str().context("input is required")?;
                Ok(text_result(&run::inspect(input.as_ref())?, false))
            }
            "download_models" => self.start_job("setup", Work::Setup { turbo: args["turbo"].as_bool().unwrap_or(false) }, &args),
            "get_job" => {
                let id = args["job_id"].as_str().context("job_id is required")?;
                let job = self.jobs.wait(id, wait_arg(&args, MAX_WAIT_S)).ok_or_else(|| errors::InvalidInput(format!("no job {id}")))?;
                self.job_response(&job)
            }
            "list_jobs" => {
                let g = self.jobs.map.lock().unwrap();
                let mut list: Vec<&Job> = g.1.values().collect();
                list.sort_by_key(|j| j.created);
                Ok(text_result(&json!({ "jobs": list.iter().map(|j| j.to_json()).collect::<Vec<_>>() }), false))
            }
            "read_guide" => Ok(json!({ "content": [{ "type": "text", "text": GUIDE }], "isError": false })),
            "check_setup" => Ok(text_result(&setup::doctor(), false)),
            "preview_glb" => {
                let glb = args["glb"].as_str().context("glb is required")?;
                let size = args["size"].as_u64().unwrap_or(384).clamp(64, 1024) as u32;
                let img = render_preview(
                    glb.as_ref(),
                    args["reference"].as_str().map(std::path::Path::new),
                    size,
                    args["wireframe"].as_bool().unwrap_or(false),
                )
                .map_err(|e| errors::InvalidInput(format!("{e:#}")))?;
                Ok(json!({ "content": [png_content(&img)?], "isError": false }))
            }
            _ => Err(errors::InvalidInput(format!("unknown tool {name}")).into()),
        }
    }

    fn send(&self, v: &Value) {
        let mut out = self.out.lock().unwrap();
        let _ = writeln!(out, "{v}");
        let _ = out.flush();
    }

    fn handle(&self, msg: Value) {
        let id = msg.get("id").cloned();
        let method = msg["method"].as_str().unwrap_or("");
        let Some(id) = id else { return };
        let reply = |result: Value| json!({ "jsonrpc": "2.0", "id": id, "result": result });
        let response = match method {
            "initialize" => reply(json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": "trellis", "title": "TRELLIS.2 image-to-3D", "version": env!("CARGO_PKG_VERSION") },
                "instructions": INSTRUCTIONS,
            })),
            "ping" => reply(json!({})),
            "tools/list" => reply(json!({ "tools": tools() })),
            "tools/call" => {
                let name = msg["params"]["name"].as_str().unwrap_or("").to_string();
                let args = msg["params"]["arguments"].clone();
                let args = if args.is_null() { json!({}) } else { args };
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.call_tool(&name, args)));
                let result = match outcome {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) => text_result(&errors::classify(&e).to_json(), true),
                    Err(p) => text_result(&errors::from_panic(p).to_json(), true),
                };
                reply(result)
            }
            _ => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": format!("method not found: {method}") } }),
        };
        self.send(&response);
    }
}

pub fn serve() -> Result<()> {
    let jobs = Arc::new(Jobs::default());
    let (tx, rx) = mpsc::channel();
    {
        let jobs = jobs.clone();
        std::thread::Builder::new().name("trellis-worker".into()).spawn(move || worker(jobs, rx))?;
    }
    let server = Arc::new(Server { jobs, queue: tx, out: Mutex::new(std::io::stdout()) });
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                server.send(&json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32700, "message": format!("parse error: {e}") } }));
                continue;
            }
        };
        // Tool calls may block while waiting for a job, so each request gets a thread.
        let s = server.clone();
        std::thread::spawn(move || s.handle(msg));
    }
    Ok(())
}
