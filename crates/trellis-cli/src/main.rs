mod errors;
mod mcp;
mod pack;
mod quads;
mod rig;
mod run;
mod setup;
mod studio;

use std::io::Write;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use trellis_core::pipeline::PipelineType;

use crate::run::{EditJob, ExportJob, ExportParams, GenerateParams};

const AFTER_HELP: &str = "\
Agents: pass --json for machine-readable output. stdout then carries one JSON
object per line (progress events, then a final {\"type\":\"result\"} or
{\"type\":\"error\"} line); logs go to stderr. Exit codes: 0 ok, 1 internal,
2 usage, 3 models missing or license not accepted (see `hint`), 4 invalid input,
5 out of memory. `trellis guide` prints the full guide: which command for which
job, JSON formats, results. `trellis mcp` serves the same tools over MCP (stdio).";

#[derive(Parser)]
#[command(name = "trellis", version, about = "Make 3D assets from images with TRELLIS.2, then clean up and optimise them, on Apple Silicon", after_help = AFTER_HELP)]
struct Cli {
    /// Machine-readable JSON lines on stdout.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args)]
struct ExportArgs {
    /// Target face count after simplification.
    #[arg(long, default_value_t = 1_000_000)]
    faces: usize,
    /// Texture atlas size in pixels.
    #[arg(long, default_value_t = 4096)]
    texture_size: u32,
    /// Skip the dual-contouring remesh (keeps the raw decoder topology).
    #[arg(long)]
    no_remesh: bool,
    /// Close pits and slits up to about twice this many cells wide (3 suits hair, fur and feathers). Fine creases get shallower.
    #[arg(long, value_name = "CELLS", conflicts_with = "no_remesh")]
    close: Option<f32>,
    /// Keep polygons that can never be seen from outside (the original keeps them; about a quarter of the mesh).
    #[arg(long)]
    keep_hidden: bool,
    /// Bake the detail lost in simplification into a normal map. Worth it below about 200k faces.
    #[arg(long)]
    normal_map: bool,
    /// Bake ambient occlusion.
    #[arg(long)]
    ao: bool,
    /// Do not write the `<output>.preview.png` contact sheet.
    #[arg(long)]
    no_preview: bool,
}

impl ExportArgs {
    fn params(&self) -> ExportParams {
        ExportParams {
            faces: self.faces,
            texture_size: self.texture_size,
            remesh: !self.no_remesh,
            close: self.close,
            preview: !self.no_preview,
            keep_hidden: self.keep_hidden,
            normal_map: self.normal_map,
            occlusion: self.ao,
        }
    }
}

#[derive(clap::Args)]
struct EditArgs {
    /// Target triangle count.
    #[arg(long)]
    faces: Option<usize>,
    /// Rebuild the surface from about this many quads (four sided faces) that follow the shape, for editing,
    /// subdividing and animating. OBJ holds them as quads, GLB as pairs of triangles. Needs `cargo xtask tools`.
    #[arg(long, conflicts_with = "faces", value_name = "N")]
    quads: Option<usize>,
    /// Extra files `<output>_lod1`, `_lod2`, ... each with half the triangles of the one before.
    #[arg(long, value_name = "N")]
    lods: Option<usize>,
    /// Bake the source's surface detail into a normal map, so a light mesh keeps its look.
    #[arg(long)]
    normal_map: bool,
    /// Bake ambient occlusion.
    #[arg(long)]
    ao: bool,
    /// Texture size in pixels (default: as the source, 2048 if it has none).
    #[arg(long)]
    texture_size: Option<u32>,
    /// Remove polygons that can never be seen from outside. Not for printing or a figure that will move.
    #[arg(long)]
    remove_hidden: bool,
    /// Close holes with a perimeter up to this share of the model's size, e.g. 0.1.
    #[arg(long, value_name = "SHARE")]
    fill_holes: Option<f32>,
    /// Rebuild as one closed skin on a grid of N cells: 32, 64, 128, 256, 512 or 1024.
    #[arg(long, value_name = "N")]
    remesh: Option<u32>,
    /// Smoothing passes (5 removes fine noise, 30 rounds off detail).
    #[arg(long, default_value_t = 0, value_name = "PASSES")]
    smooth: usize,
    /// Mirror one half onto the other: x, y or z keeps the positive side, -x, -y or -z the negative.
    #[arg(long, value_name = "AXIS", allow_hyphen_values = true)]
    mirror: Option<String>,
    /// Shade edges sharper than this many degrees hard (180: everything smooth).
    #[arg(long, default_value_t = 180.0, value_name = "DEGREES")]
    smooth_angle: f32,
    /// Keep only the N largest separate parts.
    #[arg(long, value_name = "N")]
    keep_parts: Option<usize>,
    /// Parts with less than this share of the surface are removed as dust.
    #[arg(long, default_value_t = 1e-4, value_name = "SHARE")]
    min_part: f64,
    /// Scale so the longest side has this length (metres in glTF).
    #[arg(long)]
    size: Option<f32>,
    /// Move the origin to the centre of the base.
    #[arg(long)]
    ground: bool,
    /// Skip the default cleanup (weld, broken and duplicate faces, dust, non-manifold edges, winding).
    #[arg(long)]
    no_clean: bool,
    /// Do not write the `<output>.preview.png` contact sheet.
    #[arg(long)]
    no_preview: bool,
}

impl EditArgs {
    fn options(self) -> trellis_mesh::edit::EditOptions {
        trellis_mesh::edit::EditOptions {
            clean: !self.no_clean,
            min_part: self.min_part,
            keep_parts: self.keep_parts,
            remove_hidden: self.remove_hidden,
            fill_holes: self.fill_holes,
            remesh: self.remesh,
            smooth: self.smooth,
            mirror: self.mirror,
            faces: self.faces,
            quads: self.quads,
            lods: self.lods.unwrap_or(0),
            smooth_angle: self.smooth_angle,
            normal_map: self.normal_map,
            occlusion: self.ao,
            texture_size: self.texture_size,
            size: self.size,
            ground: self.ground,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate a textured GLB from one image (any background; transparent PNGs skip background removal).
    /// Takes about 6 minutes at the default quality on an M5, 75 s with `--pipeline 512`.
    Generate {
        image: PathBuf,
        /// Output .glb (default: <image stem>.glb in the working directory).
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// `1024_cascade` (original default, most detail), `512` (about 5x faster) or `pixal3d`
        /// (follows the photo more closely; needs `trellis setup --pipeline pixal3d`, 22 GB).
        #[arg(long, default_value = "1024_cascade")]
        pipeline: PipelineType,
        /// Horizontal field of view of the photo in degrees, for `pixal3d`: about 65 for a phone,
        /// 30 to 40 for a product shot.
        #[arg(long, default_value_t = trellis_core::pipeline::DEFAULT_FOV)]
        fov: f32,
        /// Sampling steps per stage (default 12, from the model's pipeline.json).
        #[arg(long)]
        steps: Option<usize>,
        /// About half the time; very fine detail gets softer at 1024: distilled shape models by Voyager (get them with
        /// `trellis setup --turbo`, 5 GB) and fewer, better texture steps. Not for `pixal3d`.
        #[arg(long)]
        turbo: bool,
        /// Also save the raw voxel output (for `trellis export` without inference).
        #[arg(long)]
        save_raw: Option<PathBuf>,
        /// Keep this file updated with the latest progress event (JSON), for runs in the background.
        #[arg(long)]
        progress_file: Option<PathBuf>,
        #[command(flatten)]
        export: ExportArgs,
    },
    /// Export a GLB from a raw voxel file saved with `--save-raw` (no inference, ~25 s).
    Export {
        raw: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        export: ExportArgs,
    },
    /// Clean up and optimise any model (GLB, OBJ, STL): repair, polygon budget, levels of detail,
    /// smoothing, remesh, mirror, size. Textures are baked onto the new mesh. Takes seconds.
    Edit {
        input: PathBuf,
        /// Output .glb, .obj or .stl (default: <input>.edit.glb). STL is millimetres and Z up, for slicers.
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Make a folder a game can use from any model: cleaned model with normal map (20,000 triangles unless
    /// `--faces`), 2 levels of detail, collision hulls (Hullyeah), a beauty render (Jolteon), `asset.json`.
    /// Takes the options of `edit`. Without those two tools the rest is still made.
    Pack {
        input: PathBuf,
        /// Output folder (default: <input>.pack).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Most convex pieces for collision, 0 for none.
        #[arg(long, default_value_t = pack::DEFAULT_HULLS)]
        hulls: usize,
        /// Skip the beauty render.
        #[arg(long)]
        no_render: bool,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Give a standing figure (two or four legs, GLB) a skeleton, skin weights and a walk. The skeleton is
    /// found from the shape. The walk needs BoneDry; without it the rig is still made.
    Rig {
        input: PathBuf,
        /// Output .glb (default: <input>.rigged.glb).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// `biped` or `quadruped`, if the shape misleads.
        #[arg(long, value_parser = |s: &str| serde_json::from_value::<trellis_mesh::rig::Kind>(s.into()).map_err(|_| "use biped or quadruped"))]
        kind: Option<trellis_mesh::rig::Kind>,
        /// Only the skeleton and weights.
        #[arg(long)]
        no_motion: bool,
        #[arg(long)]
        no_preview: bool,
    },
    /// Film a rigged model (GLB) in a studio while it turns. Jolteon draws the frames on the CPU, ffmpeg
    /// joins them.
    Film {
        input: PathBuf,
        /// .mp4 or .gif, or .png for one picture (default: <input>.mp4).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Clip to play (default: the first one).
        #[arg(long)]
        clip: Option<String>,
        #[arg(long, default_value_t = 6.0)]
        seconds: f32,
        #[arg(long, default_value_t = 30)]
        fps: u32,
        #[arg(long, default_value_t = 1080)]
        width: u32,
        #[arg(long, default_value_t = 1350)]
        height: u32,
        /// Degrees the figure is turned at the start; 0 looks into the camera.
        #[arg(long, default_value_t = -28.0, allow_negative_numbers = true)]
        from: f32,
        /// Degrees it turns until the end.
        #[arg(long, default_value_t = 360.0, allow_negative_numbers = true)]
        sweep: f32,
        /// 1 shows the whole figure, 4 a quarter of its height.
        #[arg(long, default_value_t = 1.0)]
        zoom: f32,
        /// Height the camera looks at when zoomed in: 0 the ground, 1 the top.
        #[arg(long, default_value_t = 0.5)]
        look: f32,
    },
    /// Build organic shapes (heads, hands, hair) from a JSON description: balls and paths that melt into
    /// one closed surface. Format: `trellis guide`.
    Sculpt {
        input: PathBuf,
        /// Output .glb (default: <input>.glb).
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        no_preview: bool,
    },
    /// Make a coloured model from pictures without any AI model: the outlines cut the shape, the pictures paint
    /// it. Seconds, CPU only. Pictures: transparent or plain light background, taken straight on.
    Carve {
        front: PathBuf,
        /// Its left side: a figure looks to the left in this picture.
        #[arg(long)]
        left: Option<PathBuf>,
        /// Its right side: a figure looks to the right in this picture.
        #[arg(long)]
        right: Option<PathBuf>,
        #[arg(long)]
        back: Option<PathBuf>,
        /// Output .glb (default: <front>.glb).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Height in metres.
        #[arg(long, default_value_t = 1.0)]
        height: f32,
        /// Without a side picture: depth as a share of the width (default: as deep as the outline is round).
        #[arg(long)]
        depth: Option<f32>,
        /// 0 rounds the shape between the outlines, 1 keeps it as square as a box.
        #[arg(long, default_value_t = 0.0)]
        square: f32,
        #[arg(long, default_value_t = 20_000)]
        faces: usize,
        #[arg(long, default_value_t = 2048)]
        texture_size: u32,
        #[arg(long)]
        no_preview: bool,
    },
    /// Colour a model from pictures of its front, sides and back: base colour, roughness and normal map.
    /// The plan is JSON. Format: `trellis guide`.
    Paint {
        plan: PathBuf,
        /// Output .glb (default: <plan>.glb).
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        no_preview: bool,
    },
    /// Report on a model (GLB, OBJ, STL): polygons, holes, hidden and broken faces, UVs, and what to fix.
    Inspect { input: PathBuf },
    /// Render a model (GLB, OBJ, STL) to a PNG contact sheet (4 views) to check the result visually.
    Preview {
        glb: PathBuf,
        /// Output PNG (default: <glb>.preview.png).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Image to show in the first panel, e.g. the input photo.
        #[arg(long)]
        reference: Option<PathBuf>,
        /// Size of each view in pixels.
        #[arg(long, default_value_t = 512)]
        size: u32,
        /// Draw the polygon edges instead of the textures.
        #[arg(long)]
        wireframe: bool,
    },
    /// Check the machine and which models are downloaded.
    Doctor,
    /// Download the models (about 15 GB) into the Hugging Face cache. Safe to re-run.
    Setup {
        /// Only the files needed for this pipeline (default: both TRELLIS.2 pipelines).
        #[arg(long)]
        pipeline: Option<PipelineType>,
        /// The fast shape models for `generate --turbo` instead of the original ones.
        #[arg(long)]
        turbo: bool,
        /// Keep this file updated with the latest download event (JSON), for runs in the background.
        #[arg(long)]
        progress_file: Option<PathBuf>,
    },
    /// Serve the tools over the Model Context Protocol on stdio.
    Mcp,
    /// Print the full guide for agents: which command for which job, JSON formats, errors.
    Guide,
    /// Open Trellis Studio, the window for people.
    Ui {
        /// Photo or model to open right away.
        file: Option<PathBuf>,
    },
}

struct Output {
    json: bool,
    progress_file: Option<PathBuf>,
}

impl Output {
    fn write_line(&self, v: &Value) {
        if self.json {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{v}");
            let _ = out.flush();
        }
    }

    fn event(&self, v: Value) {
        if let Some(path) = &self.progress_file {
            let tmp = path.with_extension("tmp");
            if std::fs::write(&tmp, v.to_string()).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
        if self.json {
            self.write_line(&v);
        } else if v["type"] == "progress" {
            let step = match (v["step"].as_u64(), v["steps"].as_u64()) {
                (Some(i), Some(n)) => format!(" {i}/{n}"),
                _ => String::new(),
            };
            eprintln!("[{:>5.1}%] {}{step} ({}s)", v["percent"].as_f64().unwrap_or(0.0), v["stage"].as_str().unwrap_or(""), v["elapsed_s"]);
        }
    }

    fn result(&self, v: Value) {
        if let Some(path) = &self.progress_file {
            let _ = std::fs::write(path, v.to_string());
        }
        if self.json {
            self.write_line(&v);
        } else if v["type"] != "error" {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
        }
    }
}

fn execute(cmd: Cmd, out: &mut Output) -> anyhow::Result<Value> {
    match cmd {
        Cmd::Generate { image, output, seed, pipeline, fov, steps, turbo, save_raw, progress_file, export } => {
            out.progress_file = progress_file;
            let params = GenerateParams {
                image,
                output,
                pipeline: match pipeline {
                    PipelineType::P512 => "512".into(),
                    PipelineType::Cascade1024 => "1024_cascade".into(),
                    PipelineType::Pixal3d => "pixal3d".into(),
                },
                seed,
                fov,
                steps,
                turbo,
                save_raw,
                export: export.params(),
            };
            run::generate(&params, &mut |e| out.event(e))
        }
        Cmd::Export { raw, output, export } => run::export(&ExportJob { raw, output, export: export.params() }),
        Cmd::Edit { input, output, edit } => run::edit(&EditJob { input, output, preview: !edit.no_preview, options: edit.options() }),
        Cmd::Pack { input, output, hulls, no_render, edit } => {
            let lods = edit.lods.unwrap_or(pack::DEFAULT_LODS);
            pack::pack(&pack::PackJob {
                input,
                output_dir: output,
                hulls,
                render: !no_render,
                preview: !edit.no_preview,
                options: trellis_mesh::edit::EditOptions { lods, ..edit.options() },
            })
        }
        Cmd::Rig { input, output, kind, no_motion, no_preview } => {
            rig::rig(&rig::RigJob { input, output, kind, motion: !no_motion, preview: !no_preview })
        }
        Cmd::Film { input, output, clip, seconds, fps, width, height, from, sweep, zoom, look } => {
            rig::film(&rig::FilmJob { input, output, clip, seconds, fps, width, height, from, sweep, zoom, look })
        }
        Cmd::Sculpt { input, output, no_preview } => run::sculpt(&input, output, !no_preview),
        Cmd::Carve { front, left, right, back, output, height, depth, square, faces, texture_size, no_preview } => {
            let carve = trellis_mesh::carve::Carve { front, left, right, back, height, depth, square, faces, texture_size };
            run::carve(&run::CarveJob { output, carve }, !no_preview)
        }
        Cmd::Paint { plan, output, no_preview } => run::paint(&plan, output, !no_preview),
        Cmd::Inspect { input } => run::inspect(&input),
        Cmd::Preview { glb, output, reference, size, wireframe } => {
            let output = output.unwrap_or_else(|| run::preview_path(&glb));
            let opts = trellis_mesh::preview::PreviewOptions { size, wireframe, ..Default::default() };
            if !glb.exists() {
                return Err(errors::InvalidInput(format!("{} does not exist", glb.display())).into());
            }
            trellis_mesh::preview::preview_glb(&glb, &output, &opts, reference.as_deref())
                .map_err(|e| errors::InvalidInput(format!("{e:#}")))?;
            Ok(json!({ "type": "result", "ok": true, "preview": run::absolute(&output) }))
        }
        Cmd::Doctor => Ok(setup::doctor()),
        Cmd::Setup { pipeline, turbo, progress_file } => {
            out.progress_file = progress_file;
            setup_models(pipeline, turbo, out)
        }
        Cmd::Mcp => {
            mcp::serve()?;
            Ok(Value::Null)
        }
        Cmd::Guide => {
            // Not `print!`: a reader like `head` may close early.
            let _ = std::io::Write::write_all(&mut std::io::stdout(), mcp::GUIDE.as_bytes());
            Ok(Value::Null)
        }
        Cmd::Ui { file } => {
            studio::open(file)?;
            Ok(Value::Null)
        }
    }
}

fn setup_models(pipeline: Option<PipelineType>, turbo: bool, out: &Output) -> anyhow::Result<Value> {
    let mut downloaded = Vec::new();
    // A repo update moves `refs/main` to a new snapshot; repeat so files of the
    // old snapshot are linked into the new one (blobs are reused, not refetched).
    for _ in 0..3 {
        let todo: Vec<_> = setup::status(pipeline, turbo).into_iter().filter(|(_, p)| p.is_none()).map(|(m, _)| m).collect();
        if todo.is_empty() {
            break;
        }
        for m in todo {
            let mut last = 0u64;
            out.event(json!({ "type": "download", "repo": m.repo, "file": m.file, "bytes": 0 }));
            let path = setup::download(&m, &mut |done, total| {
                if done - last >= 64 << 20 || Some(done) == total {
                    last = done;
                    out.event(json!({ "type": "download", "repo": m.repo, "file": m.file, "bytes": done, "total_bytes": total }));
                    if !out.json {
                        eprintln!(
                            "  {}/{}: {} / {} MB",
                            m.repo,
                            m.file,
                            done >> 20,
                            total.map(|t| (t >> 20).to_string()).unwrap_or("?".into())
                        );
                    }
                }
            })?;
            downloaded.push(json!({ "repo": m.repo, "file": m.file, "path": path }));
        }
    }
    let report = setup::doctor();
    Ok(json!({ "type": "result", "ok": report["ok"], "downloaded": downloaded, "ready": report["ready"] }))
}

fn main() {
    trellis_core::init();
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            let wants_json = std::env::args().any(|a| a == "--json");
            if wants_json && e.use_stderr() {
                println!(
                    "{}",
                    json!({ "type": "error", "ok": false, "error": { "code": "usage", "message": e.to_string(), "hint": "run `trellis --help`" } })
                );
                std::process::exit(errors::EXIT_USAGE);
            }
            e.exit();
        }
    };
    let mcp = matches!(cli.cmd, Cmd::Mcp);
    let default_level = if cli.json || mcp { "warn" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| default_level.into()))
        .with_target(false)
        .with_writer(std::io::stderr)
        .init();

    let mut out = Output { json: cli.json, progress_file: None };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| execute(cli.cmd, &mut out)));
    let failure = match outcome {
        Ok(Ok(v)) => {
            if !v.is_null() {
                out.result(v);
            }
            return;
        }
        Ok(Err(e)) => errors::classify(&e),
        Err(panic) => errors::from_panic(panic),
    };
    if out.json || out.progress_file.is_some() {
        out.result(failure.to_json());
    }
    if !out.json {
        eprintln!("error [{}]: {}", failure.code, failure.message);
        if let Some(h) = &failure.hint {
            eprintln!("hint: {h}");
        }
    }
    std::process::exit(failure.exit);
}
