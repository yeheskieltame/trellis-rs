//! Trellis Studio: a window to make, inspect, repair, animate and export models. All of it is Rust: egui
//! lays out the controls, `viewer` draws the model with wgpu, and the work is the same code the command
//! line runs, on a thread of its own.

mod lang;
mod photo;
mod system;
#[cfg(test)]
mod tests;
mod viewer;
mod widgets;

use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use eframe::egui::{self, pos2, vec2, Align2, Color32, Rect, Sense, Stroke, StrokeKind, Ui, UiBuilder};
use serde_json::Value;
use trellis_mesh::edit::{EditOptions, Inspection};
use trellis_mesh::glb::File;
use trellis_mesh::model::Model;
use trellis_mesh::rig::{write::posed, Puppet};

use crate::{errors, pack, rig, run, setup};
use lang::{fill, mb, num, t};
use photo::Photo;
use viewer::{Camera, Gpu, Mode, Scene, Viewer};
use widgets::*;

const ROWAN: &[u8] = include_bytes!("rowan.glb");
const PANEL: f32 = 348.0;
const GAP: f32 = 14.0;
const PHOTOS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
const MODELS: [&str; 3] = ["glb", "obj", "stl"];
/// Descriptions a model is made from: `sculpt` and `paint` plans, Sculta scripts, raw data of a photo.
const PLANS: [&str; 3] = ["json", "sculta", "trlvox"];
/// Triangles of the copy that gets the skeleton. Hidden ones stay in it, so a little more than for a game.
const MOVING_FACES: usize = 30_000;

pub fn open(file: Option<PathBuf>) -> Result<()> {
    if let Some(f) = &file {
        ensure!(f.is_file(), errors::InvalidInput(format!("{} does not exist", f.display())));
    }
    let icon = image::load_from_memory(include_bytes!("icon.png"))?.into_rgba8();
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Trellis Studio")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([900.0, 600.0])
            .with_fullsize_content_view(true)
            .with_titlebar_shown(false)
            .with_title_shown(false)
            .with_drag_and_drop(true)
            .with_icon(egui::IconData { width: icon.width(), height: icon.height(), rgba: icon.into_raw() }),
        ..Default::default()
    };
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(new) = &mut options.wgpu_options.wgpu_setup {
        // Large models need more than the careful defaults.
        new.device_descriptor = Arc::new(|adapter| eframe::wgpu::DeviceDescriptor {
            label: Some("studio"),
            required_limits: adapter.limits(),
            ..Default::default()
        });
    }
    let start = move |cc: &eframe::CreationContext<'_>| -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>> {
        let mut studio = Studio::new(cc)?;
        if let Some(f) = file {
            studio.take(vec![f]);
        }
        Ok(Box::new(studio))
    };
    eframe::run_native("Trellis Studio", options, Box::new(start)).map_err(|e| anyhow::anyhow!("cannot open the window: {e}"))
}

/// How a version came to be; its name is made from this in the chosen language.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Origin {
    Original,
    Edit(usize),
    Rigged,
}

impl Origin {
    fn label(self) -> String {
        match self {
            Origin::Original => t("Original").into(),
            Origin::Edit(n) => fill("Edit {0}", &[&n.to_string()]),
            Origin::Rigged => t("With skeleton").into(),
        }
    }
}

struct FileEntry {
    path: PathBuf,
    bytes: u64,
}

struct Version {
    origin: Origin,
    main: PathBuf,
    files: Vec<FileEntry>,
    info: Inspection,
    clips: Clips,
    picture: Option<egui::TextureId>,
}

/// Names and seconds.
type Clips = Vec<(String, f32)>;

/// What a job hands back to the window.
enum Done {
    Version(Box<Version>, Box<Scene>, Option<String>),
    /// An older version is on the GPU again.
    Shown(usize, Box<Scene>),
    /// New files somewhere else.
    Files(String),
    /// A film or picture of the current version.
    Film(PathBuf),
}

/// What follows by itself once a photo has become a model.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Step {
    Lighten,
    Skeleton,
    Film,
}

/// A film (or one picture) while it is drawn and afterwards, to play in the window.
struct Film {
    path: PathBuf,
    total: usize,
    fps: f32,
    /// JPEG, a tenth of the memory the bare pixels would take.
    frames: Mutex<Vec<Vec<u8>>>,
    stop: AtomicBool,
}

impl Film {
    fn count(&self) -> usize {
        self.frames.lock().map_or(0, |f| f.len())
    }

    /// Keeps a frame that was just drawn, unless nobody waits for the film any more.
    fn keep(&self, png: &Path) -> Result<()> {
        ensure!(!self.stop.load(Ordering::Relaxed), "stopped");
        let mut frame = image::open(png)?;
        if self.total > 1 {
            frame = frame.thumbnail(720, 900);
        }
        let mut jpeg = Vec::new();
        frame.into_rgb8().write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 88))?;
        if let Ok(mut f) = self.frames.lock() {
            f.push(jpeg);
        }
        Ok(())
    }
}

struct Job {
    title: String,
    since: Instant,
    /// The process that makes a model, and where it says how far it is.
    child: Option<(Arc<Mutex<Child>>, PathBuf)>,
    film: Option<Arc<Film>>,
    result: mpsc::Receiver<Result<Done>>,
    /// Said about the job while it has no progress to show.
    about: &'static str,
}

impl Drop for Job {
    /// Nothing may keep the GPU busy for a result nobody waits for.
    fn drop(&mut self) {
        if let Some(mut c) = self.child.as_ref().and_then(|c| c.0.lock().ok()) {
            let _ = c.kill();
        }
        if let Some(f) = &self.film {
            f.stop.store(true, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Good,
    Bad,
}

struct Toast {
    kind: Kind,
    title: String,
    text: String,
    until: Option<Instant>,
}

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Repair,
    Animate,
    Export,
}

/// The repair form.
struct Form {
    /// `faces` counts quads instead of triangles.
    quads: bool,
    faces: String,
    lods: usize,
    clean: bool,
    remove_hidden: bool,
    fill_holes: bool,
    remesh: u32,
    smooth: usize,
    mirror: &'static str,
    size: String,
    ground: bool,
    normal_map: bool,
    occlusion: bool,
    texture_size: u32,
    /// Edges sharper than this many degrees are shaded hard; 180 for none.
    smooth_angle: u32,
    keep_parts: String,
    format: &'static str,
}

impl Default for Form {
    fn default() -> Self {
        Self {
            quads: false,
            faces: String::new(),
            lods: 0,
            clean: true,
            remove_hidden: false,
            fill_holes: false,
            remesh: 0,
            smooth: 0,
            mirror: "",
            size: String::new(),
            ground: false,
            normal_map: false,
            occlusion: false,
            texture_size: 0,
            smooth_angle: 180,
            keep_parts: String::new(),
            format: "glb",
        }
    }
}

impl Form {
    fn options(&self) -> Result<EditOptions> {
        let faces = match self.faces.replace([',', '.', ' '], "") {
            s if s.is_empty() => None,
            s => Some(s.parse().ok().context(t("The number of polygons must be a whole number"))?),
        };
        let keep_parts = match self.keep_parts.trim() {
            "" => None,
            s => Some(s.parse().ok().context(t("The number of parts must be a whole number"))?),
        };
        let size = match self.size.trim().replace(',', ".") {
            s if s.is_empty() => None,
            s => Some(s.parse().ok().context(t("The longest side must be a number"))?),
        };
        let options = EditOptions {
            faces: faces.filter(|_| !self.quads),
            quads: self.quads.then_some(faces.unwrap_or(DEFAULT_QUADS)),
            keep_parts,
            smooth_angle: self.smooth_angle as f32,
            size,
            lods: self.lods,
            clean: self.clean,
            remove_hidden: self.remove_hidden,
            fill_holes: self.fill_holes.then_some(0.1),
            remesh: (self.remesh > 0).then_some(self.remesh),
            smooth: self.smooth,
            mirror: (!self.mirror.is_empty()).then(|| self.mirror.into()),
            ground: self.ground,
            normal_map: self.normal_map,
            occlusion: self.occlusion,
            texture_size: (self.texture_size > 0).then_some(self.texture_size),
            ..Default::default()
        };
        options.validate()?;
        Ok(options)
    }
}

const DEFAULT_QUADS: usize = 5000;

/// Choices for the steps after a model stands.
struct Choices {
    legs: Option<trellis_mesh::rig::Kind>,
    motion: bool,
    pack_faces: usize,
    pack_lods: usize,
    hulls: usize,
    pack_picture: bool,
    film: FilmForm,
}

#[derive(Clone, Copy)]
struct FilmForm {
    seconds: f32,
    /// Degrees the model turns.
    turn: i32,
    gif: bool,
    size: [u32; 2],
}

impl Default for FilmForm {
    fn default() -> Self {
        Self { seconds: 6.0, turn: 360, gif: false, size: [1080, 1350] }
    }
}

impl Default for Choices {
    fn default() -> Self {
        Self {
            legs: None,
            motion: true,
            pack_faces: pack::DEFAULT_FACES,
            pack_lods: pack::DEFAULT_LODS,
            hulls: pack::DEFAULT_HULLS,
            pack_picture: true,
            film: FilmForm::default(),
        }
    }
}

pub struct Studio {
    ctx: egui::Context,
    viewer: Viewer,
    /// Program that runs `generate`: this one.
    exe: PathBuf,
    runs: PathBuf,
    scene: Option<Scene>,
    welcome: Scene,
    camera: Camera,
    goal: Camera,
    versions: Vec<Version>,
    current: usize,
    photo: Option<Photo>,
    /// The page about models and tools.
    system: Option<system::System>,
    choices: Choices,
    tab: Tab,
    form: Form,
    job: Option<Job>,
    toast: Option<Toast>,
    clip: usize,
    time: f32,
    /// Runs while the first page sways.
    clock: f32,
    playing: bool,
    skeleton: bool,
    /// Steps still to come by themselves, and how many there were with the first.
    plan: VecDeque<Step>,
    steps: usize,
    /// A step that failed while others went on; said at the end.
    missed: Option<(String, String)>,
    film: Option<Arc<Film>>,
    /// The film stands in the place of the model.
    watching: bool,
    film_time: f32,
    /// The frame on the GPU.
    screen: Option<(usize, egui::TextureHandle)>,
}

impl Studio {
    fn new(cc: &eframe::CreationContext<'_>) -> Result<Self> {
        setup(&cc.egui_ctx);
        lang::load();
        let state = cc.wgpu_render_state.as_ref().context("this Mac offers no GPU to draw with")?;
        let viewer = Viewer::new(state);
        let runs = dirs::cache_dir().unwrap_or_else(std::env::temp_dir).join("trellis-ui/runs");
        std::fs::create_dir_all(&runs)?;
        let rowan = runs.with_file_name("Rowan.glb");
        if std::fs::metadata(&rowan).map_or(0, |m| m.len()) != ROWAN.len() as u64 {
            // Under another name first: a second window may be reading it.
            let new = rowan.with_extension(format!("{}.tmp", std::process::id()));
            std::fs::write(&new, ROWAN)?;
            std::fs::rename(&new, &rowan)?;
        }
        let (_, welcome, _) = load(&viewer.gpu, &rowan)?;
        Ok(Self {
            ctx: cc.egui_ctx.clone(),
            viewer,
            exe: std::env::current_exe()?,
            runs,
            scene: None,
            welcome,
            camera: Camera { yaw: 1.1, shift: 0.42, ..Camera::HOME },
            goal: Camera { shift: 0.42, ..Camera::HOME },
            versions: Vec::new(),
            current: 0,
            photo: None,
            system: None,
            choices: Choices::default(),
            tab: Tab::Repair,
            form: Form::default(),
            job: None,
            toast: None,
            clip: 0,
            time: 0.0,
            clock: 0.0,
            playing: true,
            skeleton: false,
            plan: VecDeque::new(),
            steps: 0,
            missed: None,
            film: None,
            watching: false,
            film_time: 0.0,
            screen: None,
        })
    }

    // ------------------------------------------------------------------------------------ jobs

    fn new_dir(&self) -> Result<PathBuf> {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let dir = self.runs.join(format!("{now:x}"));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn start(
        &mut self,
        title: String,
        about: &'static str,
        child: Option<(Arc<Mutex<Child>>, PathBuf)>,
        work: impl FnOnce() -> Result<Done> + Send + 'static,
    ) {
        let (send, result) = mpsc::channel();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("{}", t("the job stopped on an internal error"))));
            let _ = send.send(done);
            ctx.request_repaint();
        });
        self.toast = None;
        self.job = Some(Job { title, since: Instant::now(), child, film: None, result, about });
    }

    /// Runs this program with `args` as a process of its own, so the memory it took is free again afterwards.
    fn start_child(&mut self, title: &str, dir: &Path, args: Vec<OsString>, then: impl FnOnce() -> Result<Done> + Send + 'static) {
        let progress = dir.join("progress.json");
        let child = std::fs::File::create(dir.join("log.txt")).and_then(|log| {
            let mut command = Command::new(&self.exe);
            command.args(args).args(["--json", "--progress-file"]).arg(&progress);
            command.stdout(Stdio::null()).stderr(log).spawn()
        });
        let child = match child {
            Ok(c) => Arc::new(Mutex::new(c)),
            Err(e) => return self.fail(fill("{0} failed", &[t(title)]), e),
        };
        self.start(t(title).into(), "", Some((child.clone(), progress.clone())), move || {
            // Looks instead of waiting, so that the window can stop it in between.
            while child.lock().is_ok_and(|mut c| matches!(c.try_wait(), Ok(None))) {
                std::thread::sleep(Duration::from_millis(100));
            }
            let last = read_json(&progress).unwrap_or(Value::Null);
            // `ok` of a download also speaks of the models that were not asked for.
            if last["ok"] != true && last["type"] != "result" {
                bail!("{}", last["error"]["message"].as_str().unwrap_or("The program stopped before it finished"));
            }
            then()
        });
    }

    /// Ends the running job and everything that would follow it.
    fn stop(&mut self) {
        if self.job.take().is_some_and(|j| j.film.is_some()) {
            self.drop_film();
        }
        self.plan.clear();
        (self.steps, self.missed) = (0, None);
    }

    fn drop_film(&mut self) {
        (self.film, self.watching, self.screen) = (None, false, None);
    }

    /// The next step of the way from a photo to a film, if one is left.
    fn next_step(&mut self) {
        match self.plan.pop_front() {
            Some(Step::Lighten) => {
                self.edit(EditOptions { faces: Some(MOVING_FACES), normal_map: true, ..Default::default() }, "glb");
            }
            Some(Step::Skeleton) => self.add_skeleton(),
            Some(Step::Film) => self.make_film(),
            None => {
                if let Some((title, why)) = self.missed.take() {
                    self.fail(title, why);
                }
            }
        }
        if self.job.is_none() {
            self.plan.clear();
            self.steps = 0;
        }
    }

    fn fail(&mut self, title: String, e: impl std::fmt::Display) {
        self.toast = Some(Toast { kind: Kind::Bad, title, text: t(&e.to_string()).into(), until: None });
    }

    fn good(&mut self, title: String, text: String) {
        self.toast = Some(Toast { kind: Kind::Good, title, text, until: Some(Instant::now() + Duration::from_secs(6)) });
    }

    /// Files from the dialog, from a drop or from the command line.
    fn take(&mut self, files: Vec<PathBuf>) {
        if files.is_empty() {
            return;
        }
        if self.job.is_some() {
            return self.fail(t("Cannot open the file yet").into(), "Wait for the running job");
        }
        let ends = |f: &Path, list: &[&str]| {
            f.extension().and_then(|e| e.to_str()).is_some_and(|e| list.contains(&e.to_ascii_lowercase().as_str()))
        };
        if let Some(model) = files.iter().find(|f| ends(f, &MODELS)).cloned() {
            let gpu = self.viewer.gpu.clone();
            let title = fill("Opening {0}", &[&name(&model)]);
            // The file stays where it is; edits go to a folder of their own.
            return self.start(title, "", None, move || version(&gpu, Origin::Original, model, Vec::new(), None));
        }
        if let Some(plan) = files.iter().find(|f| ends(f, &PLANS)).cloned() {
            return self.open_plan(plan);
        }
        let photos: Vec<PathBuf> = files.into_iter().filter(|f| ends(f, &PHOTOS)).collect();
        if photos.is_empty() {
            return self.fail(t("File type not supported").into(), "Use a picture, a GLB, OBJ or STL, or a JSON, Sculta or trlvox file");
        }
        self.open_photos(photos);
    }

    /// Builds a model from its description.
    fn open_plan(&mut self, plan: PathBuf) {
        let output = match self.new_dir() {
            Ok(d) => d.join(stem(&plan)).with_extension("glb"),
            Err(e) => return self.fail(fill("Opening {0}", &[&name(&plan)]), e),
        };
        let gpu = self.viewer.gpu.clone();
        self.start(fill("Building {0}", &[&name(&plan)]), "", None, move || {
            let since = Instant::now();
            build(&plan, &output)?;
            version(&gpu, Origin::Original, output.clone(), vec![output], Some(since.elapsed()))
        });
    }

    fn choose_file(&mut self) {
        self.choose(&[&PHOTOS[..], &MODELS[..], &PLANS[..]].concat());
    }

    fn choose(&mut self, kinds: &[&str]) {
        if let Some(files) = rfd::FileDialog::new().add_filter(t("Photo or 3D model"), kinds).pick_files() {
            self.take(files);
        }
    }

    fn apply(&mut self) {
        match self.form.options() {
            Ok(options) => self.edit(options, self.form.format),
            Err(e) => self.fail(t("Check the form").into(), format!("{e:#}")),
        }
    }

    fn edit(&mut self, options: EditOptions, format: &str) {
        let title = t("Repairing").to_string();
        let dir = match self.new_dir() {
            Ok(d) => d,
            Err(e) => return self.fail(fill("{0} failed", &[&title]), e),
        };
        let v = &self.versions[self.current];
        let (input, gpu) = (v.main.clone(), self.viewer.gpu.clone());
        let count = self.versions.iter().filter(|v| matches!(v.origin, Origin::Edit(_))).count() + 1;
        let output = dir.join(name(&input)).with_extension(format);
        self.start(title, "", None, move || {
            let since = Instant::now();
            let out = run::edit(&run::EditJob { input, output: Some(output.clone()), preview: false, options })?;
            let files = out["files"].as_array().into_iter().flatten().filter_map(|f| f["path"].as_str().map(PathBuf::from)).collect();
            version(&gpu, Origin::Edit(count), output, files, Some(since.elapsed()))
        });
    }

    fn add_skeleton(&mut self) {
        let dir = match self.new_dir() {
            Ok(d) => d,
            Err(e) => return self.fail(fill("{0} failed", &[t("Finding the skeleton")]), e),
        };
        let (input, gpu) = (self.versions[self.current].main.clone(), self.viewer.gpu.clone());
        let output = dir.join(name(&input)).with_extension("glb");
        let (kind, motion) = (self.choices.legs, self.choices.motion);
        self.start(t("Finding the skeleton").into(), "", None, move || {
            let since = Instant::now();
            rig::rig(&rig::RigJob { input, output: Some(output.clone()), kind, motion, preview: false })?;
            version(&gpu, Origin::Rigged, output.clone(), vec![output], Some(since.elapsed()))
        });
    }

    fn make_pack(&mut self) {
        let v = &self.versions[self.current];
        let input = v.main.clone();
        let out = match self.new_dir() {
            Ok(d) => d.join(format!("{}.pack", stem(&input))),
            Err(e) => return self.fail(fill("{0} failed", &[t("Packing for a game")]), e),
        };
        let c = &self.choices;
        let options = EditOptions { faces: Some(c.pack_faces), lods: c.pack_lods, ..Default::default() };
        let job = pack::PackJob { input, output_dir: Some(out.clone()), hulls: c.hulls, render: c.pack_picture, preview: false, options };
        self.start(t("Packing for a game").into(), "", None, move || {
            pack::check(&job)?;
            let done = pack::pack(&job)?;
            show_in_finder(&out);
            let skipped: Vec<&str> = done["skipped"].as_array().into_iter().flatten().filter_map(|s| s["step"].as_str()).collect();
            Ok(Done::Files(if skipped.is_empty() {
                t("The folder is open in Finder").into()
            } else {
                fill("Left out: {0}. The tool for it is not installed.", &[&skipped.join(", ")])
            }))
        });
    }

    fn make_film(&mut self) {
        let form = self.choices.film;
        let format = if form.gif { "gif" } else { "mp4" };
        self.render("Making the film", format, move |v, output, s| film_job(&v.main, output, v.clips.get(s.clip), form));
    }

    /// One picture of the model as it stands on the screen now.
    fn make_picture(&mut self) {
        self.render("Making the picture", "png", |v, output, s| {
            let mut input = v.main.clone();
            if !v.clips.is_empty() {
                input = output.with_extension("pose.glb");
                posed(&File::read(&v.main)?, s.clip, s.time)?.save(&input)?;
            }
            Ok(rig::FilmJob { input, output: Some(output.into()), from: -s.goal.yaw.to_degrees(), sweep: 0.0, ..Default::default() })
        });
    }

    /// Draws with Jolteon; the frames show in the window as they come.
    fn render(&mut self, title: &str, format: &str, job: impl FnOnce(&Version, &Path, &Self) -> Result<rig::FilmJob>) {
        let v = &self.versions[self.current];
        let job = self.new_dir().and_then(|d| job(v, &d.join(stem(&v.main)).with_extension(format), self));
        let job = match job {
            Ok(j) => j,
            Err(e) => return self.fail(fill("{0} failed", &[t(title)]), format!("{e:#}")),
        };
        let film = Arc::new(Film {
            path: job.output(),
            total: job.frames(),
            fps: job.fps as f32,
            frames: Mutex::default(),
            stop: AtomicBool::new(false),
        });
        let (ctx, keep) = (self.ctx.clone(), film.clone());
        self.start(t(title).into(), "", None, move || {
            rig::film_watched(&job, &mut |png| {
                keep.keep(png)?;
                ctx.request_repaint();
                Ok(())
            })?;
            Ok(Done::Film(job.output()))
        });
        if let Some(j) = &mut self.job {
            j.film = Some(film.clone());
        }
        (self.film, self.watching, self.film_time, self.screen) = (Some(film), true, 0.0, None);
    }

    fn show_version(&mut self, k: usize) {
        if k == self.current {
            (self.photo, self.system, self.watching) = (None, None, false);
            return;
        }
        if self.job.is_some() {
            return;
        }
        let (gpu, path) = (self.viewer.gpu.clone(), self.versions[k].main.clone());
        self.start(t("Showing the model").into(), "", None, move || Ok(Done::Shown(k, Box::new(load(&gpu, &path)?.1))));
    }

    fn save(&mut self, from: &Path) {
        let Some(to) = rfd::FileDialog::new().set_file_name(name(from)).save_file() else { return };
        if to == from {
            return;
        }
        match std::fs::copy(from, &to) {
            Ok(_) => self.good(fill("Saved as {0}", &[&name(&to)]), String::new()),
            Err(e) => self.fail(t("The file was not saved").into(), e),
        }
    }

    /// Takes the result of a finished job.
    fn collect(&mut self) {
        let Some(job) = &self.job else { return };
        let Ok(result) = job.result.try_recv() else { return };
        let filming = job.film.is_some();
        let title = self.job.take().map(|j| j.title.clone()).unwrap_or_default();
        match result {
            Ok(Done::Version(mut v, scene, took)) => {
                if v.origin == Origin::Original {
                    self.versions.drain(..).filter_map(|v| v.picture).for_each(|p| self.viewer.forget(p));
                    self.drop_film();
                    self.form = Form::default();
                    self.tab = Tab::Repair;
                    self.goal = Camera::HOME;
                    self.camera = Camera { yaw: -0.5, zoom: 1.35, shift: self.camera.shift, ..Camera::HOME };
                }
                if !v.clips.is_empty() {
                    self.tab = Tab::Animate;
                }
                v.picture = Some(self.viewer.thumbnail(&scene));
                let lost = &v.info.not_supported;
                let text = match took {
                    _ if !lost.is_empty() && v.clips.is_empty() => fill("Not read: {0}", &[&lost.join(", ")]),
                    Some(s) => fill("Done in {0} seconds", &[&s]),
                    None => String::new(),
                };
                self.good(fill("{0} is ready", &[&v.origin.label()]), text);
                self.versions.push(*v);
                self.current = self.versions.len() - 1;
                self.display(*scene);
            }
            Ok(Done::Shown(k, scene)) => {
                self.current = k;
                self.display(*scene);
            }
            Ok(Done::Files(text)) => {
                if let Some(p) = &mut self.photo {
                    p.ready = photo::Ready::look();
                }
                if self.system.is_some() {
                    self.system = Some(system::System::look());
                }
                self.good(fill("{0}: done", &[&title]), text);
            }
            Ok(Done::Film(path)) => {
                let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
                self.versions[self.current].files.push(FileEntry { path, bytes });
                (self.film_time, self.playing) = (0.0, true);
                if !self.watching {
                    self.good(fill("{0}: done", &[&title]), String::new());
                }
            }
            Err(e) => {
                if filming {
                    self.drop_film();
                }
                let (title, why) = (fill("{0} failed", &[&title]), format!("{e:#}"));
                // Without a model nothing can follow; without a skeleton there is still a film of it standing.
                if self.plan.is_empty() || self.steps - self.plan.len() == 1 {
                    self.plan.clear();
                    self.fail(title, why);
                } else {
                    self.missed = Some((title, why));
                }
            }
        }
        self.next_step();
    }

    fn display(&mut self, scene: Scene) {
        self.scene = Some(scene);
        (self.photo, self.system, self.watching) = (None, None, false);
        (self.clip, self.time, self.playing) = (0, 0.0, true);
    }

    // ------------------------------------------------------------------------------------ page

    fn stage(&mut self, ui: &mut Ui, full: Rect) {
        let ctx = ui.ctx().clone();
        let dt = ctx.input(|i| i.stable_dt).min(0.05);
        let welcome = self.scene.is_none();
        let open = !welcome || self.photo.is_some() || self.system.is_some();
        self.goal.shift = if open { -(PANEL + GAP) / full.width() } else { 0.42 };
        let bar = !welcome && !self.versions[self.current].clips.is_empty();
        self.goal.rise = if bar { 0.1 } else { 0.0 };
        let r = ui.interact(full, ui.scope_id().with("stage"), Sense::click_and_drag());
        r.widget_info(|| {
            let about = "3D model. Drag to turn, scroll to zoom, Shift and drag to pan, double click to go back to the start.";
            egui::WidgetInfo::labeled(egui::Role::Image, true, t(about))
        });
        let (delta, scroll, pinch, shift) =
            ctx.input(|i| (i.pointer.delta(), i.smooth_scroll_delta().y, i.zoom_delta(), i.modifiers.shift));
        let pan = r.dragged_by(egui::PointerButton::Secondary) || r.dragged_by(egui::PointerButton::Middle) || (r.dragged() && shift);
        let g = &mut self.goal;
        if pan {
            let k = 2.0 * g.zoom / full.height();
            g.pan = [g.pan[0] - delta.x * k, g.pan[1] + delta.y * k];
        } else if r.dragged() {
            g.yaw -= delta.x * 0.008;
            g.pitch = (g.pitch + delta.y * 0.008).clamp(-1.5, 1.5);
        }
        if r.hovered() {
            g.zoom = (g.zoom * (-scroll * 0.0022).exp() / pinch).clamp(0.05, 5.0);
        }
        if r.double_clicked() {
            *g = Camera { shift: g.shift, rise: g.rise, ..Camera::HOME };
        }
        if r.dragged() {
            ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
        }
        // On the first page he turns a little from side to side.
        let focused = ctx.input(|i| i.focused);
        if welcome && self.playing && focused && !r.dragged() {
            self.clock += dt;
            g.yaw += dt * 0.24 * (self.clock * 0.4).cos();
        }
        if !self.camera.glide(&self.goal, dt) {
            ctx.request_repaint();
        }

        let scene = self.scene.as_ref().unwrap_or(&self.welcome);
        let mut pose = None;
        if let Some(p) = &scene.puppet {
            let length = p.clips[self.clip].1.max(1e-3);
            // Another window in front needs the machine more.
            if self.playing && focused {
                self.time = (self.time + dt) % length;
                ctx.request_repaint();
            }
            pose = p.pose(self.clip, self.time.min(length)).ok();
        }
        let ppp = ctx.pixels_per_point();
        let size = [(full.width() * ppp).round() as u32, (full.height() * ppp).round() as u32];
        let id = self.viewer.draw(scene, &self.camera, size, pose.as_ref());
        ui.painter().image(id, full, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);

        if let (true, false, Some(pose)) = (self.skeleton, welcome, &pose) {
            for bone in &pose.bones {
                let [a, b] = bone.map(|p| full.min + self.viewer.project(p) * full.size());
                ui.painter().line_segment([a, b], Stroke::new(5.0, WHITE));
                ui.painter().line_segment([a, b], Stroke::new(2.5, BLUE));
            }
            for p in pose.bones.iter().flatten() {
                let p = full.min + self.viewer.project(*p) * full.size();
                ui.painter().circle(p, 4.5, WHITE, Stroke::new(2.0, BLUE));
            }
        }
    }

    /// The film in the place of the model, and its own bar below.
    fn film_page(&mut self, ui: &mut Ui, full: Rect) {
        let Some(film) = self.film.clone() else { return };
        let ctx = ui.ctx().clone();
        let count = film.count();
        let running = self.job.as_ref().is_some_and(|j| j.film.is_some());
        let length = film.total as f32 / film.fps;
        if !running && self.playing && count > 1 && ctx.input(|i| i.focused) {
            self.film_time = (self.film_time + ctx.input(|i| i.stable_dt).min(0.05)) % length;
            ctx.request_repaint();
        }
        let last = count.saturating_sub(1);
        let k = if running { last } else { ((self.film_time * film.fps) as usize).min(last) };
        if count > 0 && self.screen.as_ref().is_none_or(|s| s.0 != k) {
            let frame = film.frames.lock().ok().and_then(|f| image::load_from_memory(&f[k]).ok()).map(image::DynamicImage::into_rgb8);
            if let Some(i) = frame {
                let picture = egui::ColorImage::from_rgb([i.width() as usize, i.height() as usize], i.as_raw());
                match &mut self.screen {
                    Some((at, texture)) => {
                        texture.set(picture, Default::default());
                        *at = k;
                    }
                    None => self.screen = Some((k, ctx.load_texture("film", picture, Default::default()))),
                }
            }
        }

        ui.painter().rect_filled(full, 0.0, STAGE);
        let free = Rect::from_min_max(pos2(GAP + 118.0, 50.0), pos2(full.right() - PANEL - 2.0 * GAP, full.bottom() - 92.0));
        let size = self.screen.as_ref().map_or(vec2(1080.0, 1350.0), |s| s.1.resolution_vec2());
        let at = Rect::from_center_size(free.center(), size * (free.width() / size.x).min(free.height() / size.y));
        ui.painter().add(SHADOW.as_shape(at, 18.0));
        ui.painter().rect_filled(at, 18.0, WHITE);
        if let Some((_, texture)) = &self.screen {
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            ui.painter().add(egui::epaint::RectShape::filled(at, 18.0, Color32::WHITE).with_texture(texture.id(), uv));
        } else {
            put(ui, at.center(), Align2::CENTER_CENTER, t("Drawing the first frame"), 14.0, 500.0, MUTED);
        }

        let bar = Rect::from_center_size(pos2(free.center().x, full.bottom() - 48.0), vec2(free.width().min(560.0), 58.0));
        ui.painter().add(SHADOW.as_shape(bar, 29.0));
        ui.painter().rect_filled(bar, 29.0, WHITE);
        let (mut save, mut stop) = (false, false);
        let right = egui::Layout::right_to_left(egui::Align::Center);
        ui.scope_builder(UiBuilder::new().max_rect(bar.shrink(10.0)).layout(right), |ui| {
            if button(ui, t("Back to the model"), Look::Line, vec2(0.0, 36.0), None).clicked() {
                self.watching = false;
            }
            if running {
                stop = button(ui, t("Stop"), Look::Line, vec2(0.0, 36.0), None).clicked();
            } else {
                save = button(ui, t("Save"), Look::Dark, vec2(0.0, 36.0), None).clicked();
            }
            let rest = ui.available_rect_before_wrap();
            ui.scope_builder(UiBuilder::new().max_rect(rest).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
                if running {
                    let line = pos2(rest.left() + 8.0, rest.center().y);
                    put(ui, line - vec2(0.0, 5.0), Align2::LEFT_CENTER, &frames_done(&film), 12.5, 500.0, INK);
                    let track = Rect::from_min_size(line + vec2(0.0, 7.0), vec2(rest.width() - 20.0, 4.0));
                    let done = Rect::from_min_size(track.min, vec2(track.width() * count as f32 / film.total as f32, 4.0));
                    ui.painter().rect_filled(track, 2.0, TRACK);
                    ui.painter().rect_filled(done, 2.0, BLUE);
                } else if film.total > 1 {
                    if play(ui, self.playing, t(if self.playing { "Pause" } else { "Play" })).clicked() {
                        self.playing = !self.playing;
                    }
                    if timeline(ui, t("Time"), &mut self.film_time, length) {
                        self.playing = false;
                    }
                } else {
                    put(ui, rest.left_center() + vec2(10.0, 0.0), Align2::LEFT_CENTER, &name(&film.path), 13.0, 500.0, INK);
                }
            });
        });
        if stop {
            self.stop();
        } else if save {
            self.save(&film.path);
        }
    }

    fn welcome_page(&mut self, ui: &mut Ui, full: Rect) {
        let left = 64.0;
        let wide = (full.width() * 0.44).clamp(340.0, 560.0);
        let rect = Rect::from_min_max(pos2(left, full.center().y - 170.0), pos2(left + wide, full.bottom() - 40.0));
        ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
            let size = (full.width() * 0.041).clamp(36.0, 54.0);
            ui.add(egui::Label::new(text(t("Drop a photo or a 3D model here."), size, 640.0).line_height(Some(size * 1.08))).wrap());
            ui.add_space(8.0);
            let about = "A photo becomes a 3D model, gets a skeleton, walks and is filmed, all in one go. A front and a side picture work even without an AI model. Everything runs on this Mac.";
            ui.add(egui::Label::new(text(t(about), 16.0, 400.0).color(MUTED).line_height(Some(24.0))).wrap());
            ui.add_space(18.0);
            let off = self.job.is_some().then(|| t("Wait for the running job"));
            ui.horizontal_wrapped(|ui| {
                if button(ui, t("Choose a photo"), Look::Primary, vec2(0.0, 50.0), off).clicked() {
                    self.choose(&PHOTOS);
                }
                if button(ui, t("Open a 3D model"), Look::Dark, vec2(0.0, 50.0), off).clicked() {
                    self.choose(&MODELS);
                }
                if button(ui, t("Try it with Rowan"), Look::Line, vec2(0.0, 50.0), off).clicked() {
                    let rowan = self.runs.with_file_name("Rowan.glb");
                    self.take(vec![rowan]);
                }
            });
        });
        let at = full.right_bottom() - vec2(24.0, 20.0);
        put(ui, at, Align2::RIGHT_BOTTOM, t("Rowan was made with this tool, from drawings and text."), 12.5, 400.0, MUTED);
    }

    fn top_bar(&mut self, ui: &mut Ui, full: Rect) {
        // The three window buttons of macOS stand in the corner.
        let title = put(ui, pos2(92.0, 17.0), Align2::LEFT_CENTER, "Trellis Studio", 14.0, 620.0, INK);
        if self.scene.is_none() {
            return;
        }
        let v = &self.versions[self.current];
        put(ui, pos2(title.right() + 10.0, 17.0), Align2::LEFT_CENTER, &name(&v.main), 13.5, 400.0, MUTED);
        if self.watching {
            return;
        }
        let free = full.width() - PANEL - GAP;
        let bar = Rect::from_min_size(pos2(GAP + 4.0, 42.0), vec2(free - 30.0, 40.0));
        ui.scope_builder(UiBuilder::new().max_rect(bar).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            let modes = [(Mode::Texture, t("Texture")), (Mode::Shape, t("Shape")), (Mode::Normals, t("Normals"))];
            segments(ui, "modes", WHITE, None, &modes, &mut self.viewer.mode);
            let look = if self.viewer.wire { Look::Dark } else { Look::Plain };
            if button(ui, t("Polygons"), look, vec2(0.0, 36.0), None).clicked() {
                self.viewer.wire = !self.viewer.wire;
            }
        });
    }

    fn language(&mut self, ui: &mut Ui, full: Rect) {
        let label = if lang::indonesian() { "English" } else { "Bahasa Indonesia" };
        let rect = Rect::from_min_size(pos2(GAP + 4.0, full.bottom() - 58.0), vec2(160.0, 44.0));
        let (mut toggle, mut system) = (false, false);
        ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            for (label, pressed) in [(t("Models and tools"), &mut system), (label, &mut toggle)] {
                let r = ui.add(egui::Label::new(text(label, 12.5, 500.0).color(MUTED)).sense(Sense::click()));
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
                *pressed = r.on_hover_cursor(egui::CursorIcon::PointingHand).clicked();
            }
        });
        if toggle {
            lang::toggle();
        } else if system {
            self.show_system();
        }
    }

    /// Every version with a picture of its own, down the left side.
    fn version_list(&mut self, ui: &mut Ui, full: Rect) {
        let rect = Rect::from_min_max(pos2(GAP + 4.0, 98.0), pos2(GAP + 4.0 + 104.0, full.bottom() - 72.0));
        let mut chosen = None;
        ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
            egui::ScrollArea::vertical().id_salt("versions").show(ui, |ui| {
                for (k, v) in self.versions.iter().enumerate() {
                    let on = k == self.current && self.photo.is_none() && self.system.is_none() && !self.watching;
                    let (card, r) = ui.allocate_exact_size(vec2(100.0, 124.0), Sense::click());
                    let label = v.origin.label();
                    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, on, &label));
                    let lift = ui.ctx().animate_bool_with_time(r.id, r.hovered() && !on, 0.12);
                    let card = card.shrink(2.0).translate(vec2(0.0, -2.0 * lift));
                    ui.painter().rect_filled(card, 16.0, if on { INK } else { WHITE });
                    if let Some(p) = v.picture {
                        let at = Rect::from_min_size(card.min + vec2(5.0, 5.0), vec2(card.width() - 10.0, 72.0));
                        let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
                        ui.painter().rect_filled(at, 11.0, STAGE);
                        ui.painter().image(p, Rect::from_center_size(at.center(), vec2(68.0, 68.0)), uv, Color32::WHITE);
                    }
                    let (ink, soft) = if on { (WHITE, Color32::from_rgb(0xc4, 0xc6, 0xbf)) } else { (INK, MUTED) };
                    put(ui, card.left_bottom() + vec2(10.0, -23.0), Align2::LEFT_BOTTOM, &label, 12.0, 590.0, ink);
                    let faces = if v.info.quads { fill("{0} quads", &[&num(v.info.mesh.faces / 2)]) } else { num(v.info.mesh.faces) };
                    put(ui, card.left_bottom() + vec2(10.0, -8.0), Align2::LEFT_BOTTOM, &faces, 11.5, 400.0, soft);
                    if r.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        chosen = Some(k);
                    }
                }
            });
        });
        if let Some(k) = chosen {
            self.show_version(k);
        }
    }

    /// Play, clips and a line to drag through time, under the model.
    fn play_bar(&mut self, ui: &mut Ui, full: Rect) {
        let clips = self.versions[self.current].clips.clone();
        let Some((_, length)) = clips.get(self.clip) else { return };
        let wide = 430.0f32.min(full.width() - PANEL - 180.0);
        let middle = (full.width() - PANEL - GAP) / 2.0;
        let bar = Rect::from_center_size(pos2(middle, full.bottom() - 48.0), vec2(wide, 58.0));
        ui.interact(bar, ui.scope_id().with("bar"), Sense::click_and_drag());
        ui.painter().add(SHADOW.as_shape(bar, 29.0));
        ui.painter().rect_filled(bar, 29.0, WHITE);
        let inner = bar.shrink2(vec2(10.0, 10.0));
        ui.scope_builder(UiBuilder::new().max_rect(inner).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            if play(ui, self.playing, t(if self.playing { "Pause" } else { "Play" })).clicked() {
                self.playing = !self.playing;
            }
            let names: Vec<(usize, &str)> = clips.iter().enumerate().map(|(k, c)| (k, clip_name(&c.0))).collect();
            let before = self.clip;
            // More than a few clips would not fit side by side.
            if names.len() <= 3 {
                segments(ui, "clips", TRACK, None, &names, &mut self.clip);
            } else {
                choice(ui, "clips", &names, &mut self.clip);
            }
            if self.clip != before {
                self.time = 0.0;
            }
            if timeline(ui, t("Time"), &mut self.time, *length) {
                self.playing = false;
            }
        });
    }

    fn panel(&mut self, ui: &mut Ui, full: Rect) {
        let open = self.scene.is_some() || self.photo.is_some() || self.system.is_some();
        let slide = ui.ctx().animate_bool_with_time_and_easing(ui.scope_id().with("panel"), open, 0.32, egui::emath::easing::cubic_out);
        if slide == 0.0 {
            return;
        }
        let x = full.right() - (PANEL + GAP) * slide;
        let rect = Rect::from_min_size(pos2(x, full.top() + GAP), vec2(PANEL, full.height() - 2.0 * GAP));
        // Keeps the wheel and the pointer from reaching the model behind it.
        ui.interact(rect, ui.scope_id().with("panel"), Sense::click_and_drag());
        ui.painter().add(SHADOW.as_shape(rect, 24.0));
        ui.painter().rect_filled(rect, 24.0, PAPER);
        let inner = rect.shrink2(vec2(20.0, 20.0));
        ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
            ui.set_clip_rect(rect);
            if self.system.is_some() {
                self.system_panel(ui, inner);
            } else if self.photo.is_some() {
                self.photo_panel(ui, inner);
            } else if self.scene.is_some() {
                self.model_panel(ui, inner);
            }
        });
    }

    /// The main button at the foot of the panel and a quiet one below it.
    #[allow(clippy::too_many_arguments)]
    fn footer(
        &mut self,
        ui: &mut Ui,
        inner: Rect,
        label: &str,
        off: Option<&str>,
        act: impl FnOnce(&mut Self),
        second: &str,
        other: impl FnOnce(&mut Self),
    ) {
        let rect = Rect::from_min_max(pos2(inner.left(), inner.bottom() - FOOT), inner.max);
        ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
            if button(ui, label, Look::Primary, vec2(inner.width(), 50.0), off.map(t)).clicked() {
                act(self);
            }
            let busy = self.job.is_some().then(|| t("Wait for the running job"));
            if button(ui, second, Look::Line, vec2(inner.width(), 42.0), busy).clicked() {
                other(self);
            }
        });
    }

    fn model_panel(&mut self, ui: &mut Ui, inner: Rect) {
        let info = &self.versions[self.current].info;
        let m = &info.mesh;
        let faces = ui.ctx().animate_value_with_time(ui.scope_id().with("faces"), m.faces as f32, 0.6);
        // The animation counts in f32; the number at rest is the exact one.
        let faces = if (faces - m.faces as f32).abs() < 0.5 { m.faces } else { faces.round() as usize };
        let faces = if info.quads { faces / 2 } else { faces };
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.label(text(num(faces), 44.0, 620.0));
        let size = info.size.map(lang::decimal).join(" × ");
        let parts = if m.parts == 1 { t("one part").into() } else { fill("{0} parts", &[&num(m.parts)]) };
        let texture = if info.textures { fill("texture {0} px", &[&info.texture_size.to_string()]) } else { t("no texture").into() };
        let kind = if info.quads { fill("quads, {0}, {1}", &[&parts, &texture]) } else { fill("triangles, {0}, {1}", &[&parts, &texture]) };
        ui.label(text(kind, 13.5, 400.0).color(MUTED));
        ui.label(text(format!("{size} m"), 13.5, 400.0).color(MUTED));
        ui.add_space(10.0);
        let tabs = [(Tab::Repair, t("Repair")), (Tab::Animate, t("Animate")), (Tab::Export, t("Export"))];
        segments(ui, "tabs", TRACK, Some(inner.width()), &tabs, &mut self.tab);
        ui.add_space(6.0);
        let single = self.tab == Tab::Export || (self.tab == Tab::Animate && !self.versions[self.current].clips.is_empty());
        let foot = if single { 42.0 } else { FOOT };
        let body = Rect::from_min_max(pos2(inner.left(), ui.cursor().top()), pos2(inner.right(), inner.bottom() - foot - 10.0));
        ui.scope_builder(UiBuilder::new().max_rect(body), |ui| {
            ui.set_clip_rect(body.expand2(vec2(6.0, 0.0)));
            egui::ScrollArea::vertical().id_salt(self.tab as u8).auto_shrink(false).show(ui, |ui| {
                ui.set_width(inner.width());
                match self.tab {
                    Tab::Repair => self.repair(ui),
                    Tab::Animate => self.animate(ui),
                    Tab::Export => self.export(ui),
                }
                ui.add_space(8.0);
            });
        });
        let busy = self.job.is_some().then_some("Wait for the running job");
        let another = t("New photo or model");
        match self.tab {
            Tab::Repair => self.footer(ui, inner, t("Apply"), busy, Self::apply, another, Self::choose_file),
            Tab::Animate if self.versions[self.current].clips.is_empty() => {
                let v = &self.versions[self.current];
                let glb = v.main.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb"));
                let off = (!glb).then_some("A skeleton needs a GLB. Press Apply under Repair with the format GLB first.").or(busy);
                self.footer(ui, inner, t("Find the skeleton"), off, Self::add_skeleton, another, Self::choose_file);
            }
            _ => {
                let rect = Rect::from_min_max(pos2(inner.left(), inner.bottom() - 42.0), inner.max);
                ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
                    if button(ui, another, Look::Line, vec2(inner.width(), 42.0), busy.map(t)).clicked() {
                        self.choose_file();
                    }
                });
            }
        }
    }

    fn repair(&mut self, ui: &mut Ui) {
        let v = &self.versions[self.current];
        let (i, m) = (&v.info, &v.info.mesh);
        let f = &mut self.form;
        let mut set = false;
        ui.spacing_mut().item_spacing.y = 8.0;
        ui.add_space(6.0);
        if i.hidden_faces * 100 > m.faces && advice(ui, &fill("{0} triangles are never seen", &[&num(i.hidden_faces)]), Some(t("Remove"))) {
            (f.remove_hidden, set) = (true, true);
        }
        if m.holes > 0 && advice(ui, &fill("{0} holes", &[&num(m.holes)]), Some(t("Close"))) {
            (f.fill_holes, set) = (true, true);
        }
        if m.degenerate_faces + m.duplicate_faces + m.flipped_edges > 0 && advice(ui, t("Broken or flipped faces"), Some(t("Clean"))) {
            (f.clean, set) = (true, true);
        }
        if m.faces > 200_000 && advice(ui, t("Heavy for games and the web"), Some(t("Lighten"))) {
            (f.faces, f.normal_map, set) = ("20000".into(), true, true);
        }
        if m.watertight {
            advice(ui, t("Closed and watertight, ready to 3D print"), None);
        }
        if !v.clips.is_empty() {
            advice(ui, t("A repaired copy has no skeleton. Repair first, then animate."), None);
        }

        heading(ui, t("Polygon count"));
        let before = f.quads;
        segments(ui, "quads", TRACK, Some(ui.available_width()), &[(false, t("Triangles")), (true, t("Quads"))], &mut f.quads);
        if f.quads != before {
            f.faces.clear();
        }
        let mut build = false;
        if f.quads {
            let about = "Four sided faces that follow the shape: easy to edit, subdivide and animate. Choose OBJ to keep them as quads in other programs.";
            ui.add(egui::Label::new(note(t(about))).wrap());
            if !system::quads_ready() {
                build = advice(ui, t("Quads need a tool that is not here yet"), Some(t("Build it")));
            }
            row(ui, t("Quads"), t("About this many"), |ui| number(ui, &mut f.faces, &num(DEFAULT_QUADS)));
        } else {
            row(ui, t("Triangles"), t("Empty keeps it as it is"), |ui| number(ui, &mut f.faces, &num(m.faces)));
        }
        let wide = (ui.available_width() - 18.0) / 4.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for n in if f.quads { [1_500, 5_000, 10_000, 20_000] } else { [5_000, 20_000, 50_000, 200_000] } {
                if button(ui, &num(n), Look::Line, vec2(wide, 30.0), None).clicked() {
                    f.faces = n.to_string();
                }
            }
        });
        row(ui, t("Levels of detail"), t("Each has half the polygons of the one before"), |ui| {
            let options = [(0, t("No")), (1, "1"), (2, "2"), (3, "3"), (4, "4")];
            choice(ui, "lods", &options, &mut f.lods);
        });

        heading(ui, t("Clean up"));
        switch_row(ui, t("Clean the mesh"), t("Weld points, drop broken faces and dust"), &mut f.clean);
        switch_row(ui, t("Remove parts that are never seen"), "", &mut f.remove_hidden);
        switch_row(ui, t("Close small holes"), "", &mut f.fill_holes);
        row(ui, t("Rebuild as one closed skin"), t("For 3D printing, the old topology is lost"), |ui| {
            choice(ui, "remesh", &[(0, t("No")), (128, t("Coarse")), (256, t("Medium")), (512, t("Fine"))], &mut f.remesh);
        });

        row(ui, t("Keep only the largest parts"), t("Empty keeps all"), |ui| number(ui, &mut f.keep_parts, &num(m.parts)));

        heading(ui, t("Shape"));
        let passes = if f.smooth == 0 { t("No").into() } else { fill("{0} passes", &[&f.smooth.to_string()]) };
        row(ui, t("Smooth"), &passes, |ui| {
            ui.spacing_mut().slider_width = 112.0;
            ui.visuals_mut().selection.bg_fill = BLUE;
            ui.visuals_mut().widgets.inactive.bg_fill = TRACK;
            ui.add(egui::Slider::new(&mut f.smooth, 0..=30).show_value(false).trailing_fill(true));
        });
        row(ui, t("Mirror"), "", |ui| {
            let sides = ["x", "-x", "y", "-y", "z", "-z"];
            let names = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"].map(|s| fill("{0} side", &[s]));
            let mut options = vec![("", t("No"))];
            options.extend(sides.into_iter().zip(names.iter().map(String::as_str)));
            choice(ui, "mirror", &options, &mut f.mirror);
        });
        let longest = i.size.iter().copied().fold(0.0, f32::max);
        row(ui, t("Longest side in metres"), t("Empty keeps it as it is"), |ui| number(ui, &mut f.size, &lang::decimal(longest)));
        switch_row(ui, t("Put on the floor"), "", &mut f.ground);

        heading(ui, t("Texture and output"));
        switch_row(ui, t("Normal map"), t("Fine detail stays visible on a light mesh"), &mut f.normal_map);
        switch_row(ui, t("Ambient occlusion"), t("Soft shade in folds and corners"), &mut f.occlusion);
        row(ui, t("Hard edges"), t("Edges sharper than this look sharp"), |ui| {
            choice(ui, "angle", &[(180, t("None")), (60, "60°"), (40, "40°"), (25, "25°")], &mut f.smooth_angle);
        });
        row(ui, t("Texture size"), "", |ui| {
            let options = [(0, t("As the source")), (512, "512"), (1024, "1024"), (2048, "2048"), (4096, "4096")];
            choice(ui, "texture", &options, &mut f.texture_size);
        });
        row(ui, t("Format"), "", |ui| choice(ui, "format", &[("glb", "GLB"), ("obj", "OBJ"), ("stl", "STL")], &mut f.format));
        if build {
            self.build_tools();
        }
        if set {
            self.good(t("Option set").into(), t("Press Apply to run it").into());
        }
    }

    fn animate(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 8.0;
        ui.add_space(8.0);
        let clips = &self.versions[self.current].clips;
        if clips.is_empty() {
            ui.label(text(t("Make it walk"), 20.0, 640.0));
            let about =
                "The skeleton is found from the shape: two legs get a walk and an idle, four legs a trot. The texture stays as it is.";
            ui.add(egui::Label::new(text(t(about), 13.5, 400.0).color(MUTED).line_height(Some(20.0))).wrap());
            ui.add_space(4.0);
            let needs = "The figure has to stand upright, with space between the legs and between arms and body.";
            advice(ui, t(needs), None);
            row(ui, t("Legs"), t("Say it if the wrong number was found"), |ui| {
                use trellis_mesh::rig::Kind::{Biped, Quadruped};
                let options = [(None, t("Automatic")), (Some(Biped), t("Two")), (Some(Quadruped), t("Four"))];
                choice(ui, "legs", &options, &mut self.choices.legs);
            });
            switch_row(ui, t("Add movements"), t("Off gives only the skeleton"), &mut self.choices.motion);
            return;
        }
        ui.label(text(fill("{0} movements", &[&clips.len().to_string()]), 20.0, 640.0));
        for (clip, seconds) in clips {
            row(ui, clip_name(clip), "", |ui| ui.label(note(fill("{0} s", &[&lang::decimal(*seconds)]))));
        }
        switch_row(ui, t("Show the skeleton"), "", &mut self.skeleton);
    }

    fn export(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 8.0;
        let busy = self.job.is_some().then(|| t("Wait for the running job"));
        heading(ui, t("Files of this version"));
        let v = &self.versions[self.current];
        let (mut save, mut finder) = (None, false);
        for f in &v.files {
            row(ui, &name(&f.path), &mb(f.bytes), |ui| {
                if button(ui, t("Save"), Look::Line, vec2(0.0, 32.0), None).clicked() {
                    save = Some(f.path.clone());
                }
            });
        }
        if button(ui, t("Show in Finder"), Look::Line, vec2(0.0, 34.0), None).clicked() {
            finder = true;
        }
        heading(ui, t("For a game"));
        let about = "One folder: the model with a normal map, lighter versions for far away, collision shapes and a picture.";
        ui.add(egui::Label::new(note(t(about))).wrap());
        let c = &mut self.choices;
        row(ui, t("Triangles"), "", |ui| {
            let counts = [5_000, 10_000, 20_000, 50_000, 100_000];
            let names = counts.map(num);
            let options: Vec<(usize, &str)> = counts.into_iter().zip(names.iter().map(String::as_str)).collect();
            choice(ui, "pack faces", &options, &mut c.pack_faces);
        });
        row(ui, t("Levels of detail"), "", |ui| {
            choice(ui, "pack lods", &[(0, t("No")), (1, "1"), (2, "2"), (3, "3"), (4, "4")], &mut c.pack_lods);
        });
        row(ui, t("Collision shapes"), t("At most this many"), |ui| {
            choice(ui, "hulls", &[(0, t("No")), (1, "1"), (4, "4"), (8, "8"), (16, "16"), (32, "32")], &mut c.hulls);
        });
        switch_row(ui, t("Picture"), "", &mut c.pack_picture);
        let pack = button(ui, t("Make the folder"), Look::Dark, vec2(0.0, 40.0), busy).clicked();
        heading(ui, t("Film and picture"));
        let about = "Drawn in a studio: a film of the moving model, or one picture as you see it now. Both show up here.";
        ui.add(egui::Label::new(note(t(about))).wrap());
        let f = &mut self.choices.film;
        row(ui, t("Length"), "", |ui| {
            let seconds = [3, 6, 10, 15];
            let names = seconds.map(|s| fill("{0} s", &[&s.to_string()]));
            let mut now = f.seconds as i32;
            let options: Vec<(i32, &str)> = seconds.into_iter().zip(names.iter().map(String::as_str)).collect();
            choice(ui, "film length", &options, &mut now);
            f.seconds = now as f32;
        });
        row(ui, t("Turns"), "", |ui| {
            choice(ui, "film turn", &[(0, t("No")), (180, t("Half")), (360, t("Once")), (720, t("Twice"))], &mut f.turn);
        });
        row(ui, t("Picture shape"), "", |ui| {
            let options =
                [([1080, 1350], t("Upright")), ([1080, 1080], t("Square")), ([1920, 1080], t("Wide")), ([1080, 1920], t("Phone"))];
            choice(ui, "film size", &options, &mut f.size);
        });
        row(ui, t("Format"), "", |ui| choice(ui, "film format", &[(false, "MP4"), (true, "GIF")], &mut f.gif));
        let (mut film, mut picture, mut watch) = (false, false, false);
        ui.horizontal_wrapped(|ui| {
            let missing = missing_tool(&["jolteon", "ffmpeg"]);
            film = button(ui, t("Make the film"), Look::Dark, vec2(0.0, 40.0), busy.or(missing.as_deref())).clicked();
            let missing = missing_tool(&["jolteon"]);
            picture = button(ui, t("Make a picture"), Look::Dark, vec2(0.0, 40.0), busy.or(missing.as_deref())).clicked();
            if self.film.is_some() && !self.watching {
                watch = button(ui, t("Show the last one"), Look::Line, vec2(0.0, 40.0), None).clicked();
            }
        });
        if watch {
            self.watching = true;
        }
        if finder {
            show_in_finder(&self.versions[self.current].main);
        }
        if let Some(path) = save {
            self.save(&path);
        } else if pack {
            self.make_pack();
        } else if film {
            self.make_film();
        } else if picture {
            self.make_picture();
        }
    }

    fn messages(&mut self, ui: &mut Ui, full: Rect) {
        if self.toast.as_ref().and_then(|t| t.until).is_some_and(|u| u < Instant::now()) {
            self.toast = None;
        }
        // The film page tells how far the film is itself.
        let shown = self.toast.is_some() || self.job.as_ref().is_some_and(|j| j.film.is_none() || !self.watching);
        let slide = ui.ctx().animate_bool_with_time_and_easing(ui.scope_id().with("toast"), shown, 0.22, egui::emath::easing::cubic_out);
        if !shown {
            return;
        }
        let (title, about, progress, kind) = match (&self.job, &self.toast) {
            (Some(j), _) => {
                ui.ctx().request_repaint_after(Duration::from_millis(33));
                let p = match &j.film {
                    Some(f) => Some((frames_done(f), 100.0 * f.count() as f64 / f.total as f64)),
                    None => j.child.as_ref().and_then(|c| progress(&read_json(&c.1)?)),
                };
                let about = match &p {
                    Some(p) => p.0.clone(),
                    None if j.since.elapsed().as_secs() >= 3 => {
                        let clock = fill("{0} s", &[&j.since.elapsed().as_secs().to_string()]);
                        if j.about.is_empty() {
                            clock
                        } else {
                            format!("{} {clock}", t(j.about))
                        }
                    }
                    None => t(j.about).into(),
                };
                let title = match self.steps {
                    0 | 1 => j.title.clone(),
                    n => format!("{}: {}", fill("Step {0} of {1}", &[&(n - self.plan.len()).to_string(), &n.to_string()]), j.title),
                };
                (title, about, p.map(|p| p.1), None)
            }
            (None, Some(x)) => (x.title.clone(), x.text.clone(), None, Some(x.kind)),
            (None, None) => return,
        };
        if let Some(until) = self.toast.as_ref().and_then(|t| t.until) {
            ui.ctx().request_repaint_after(until.saturating_duration_since(Instant::now()) + Duration::from_millis(20));
        }
        let panel = if self.scene.is_some() || self.photo.is_some() || self.system.is_some() { PANEL + GAP } else { 0.0 };
        let playing = self.watching || (self.scene.is_some() && !self.versions[self.current].clips.is_empty());
        let bottom = full.bottom() - if playing { 92.0 } else { 24.0 } + 24.0 * (1.0 - slide);
        let can_stop = self.job.as_ref().is_some_and(|j| j.child.is_some() || j.film.is_some());
        let (mut close, mut stop) = (false, false);
        egui::Area::new(ui.scope_id().with("message"))
            .order(egui::Order::Foreground)
            .pivot(Align2::RIGHT_BOTTOM)
            .fixed_pos(pos2(full.right() - panel - 20.0, bottom))
            .show(ui.ctx(), |ui| {
                ui.multiply_opacity(slide);
                egui::Frame::new().fill(WHITE).corner_radius(18).shadow(SHADOW).inner_margin(16).show(ui, |ui| {
                    ui.set_width(270.0);
                    ui.horizontal_top(|ui| {
                        let (dot, _) = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::hover());
                        let c = dot.center();
                        match kind {
                            None => {
                                egui::Spinner::new().color(BLUE).size(22.0).paint_at(ui, dot);
                            }
                            Some(Kind::Good) => {
                                ui.painter().circle_filled(c, 12.0, SKY);
                                let tick = vec![c + vec2(-4.5, 0.5), c + vec2(-1.2, 4.0), c + vec2(5.0, -3.5)];
                                ui.painter().line(tick, Stroke::new(2.0, BLUE));
                            }
                            Some(Kind::Bad) => {
                                ui.painter().circle_filled(c, 12.0, PEACH);
                                put(ui, c, Align2::CENTER_CENTER, "!", 14.0, 700.0, BAD);
                            }
                        }
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.add(egui::Label::new(text(&title, 14.0, 600.0)).wrap());
                            if !about.is_empty() {
                                ui.add(egui::Label::new(text(&about, 13.0, 400.0).color(MUTED)).wrap());
                            }
                            if let Some(p) = progress {
                                ui.add_space(4.0);
                                let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
                                ui.painter().rect_filled(bar, 3.0, TRACK);
                                let p = ui.ctx().animate_value_with_time(ui.scope_id().with("bar"), p as f32 / 100.0, 0.4);
                                let done = Rect::from_min_size(bar.min, vec2(bar.width() * p.clamp(0.0, 1.0), bar.height()));
                                ui.painter().rect_filled(done, 3.0, BLUE);
                            }
                            if can_stop {
                                ui.add_space(6.0);
                                stop = button(ui, t("Stop"), Look::Line, vec2(0.0, 30.0), None).clicked();
                            }
                            if kind == Some(Kind::Bad) {
                                ui.add_space(4.0);
                                close = button(ui, t("Close"), Look::Line, vec2(0.0, 30.0), None).clicked();
                            }
                        });
                    });
                });
            });
        if close {
            self.toast = None;
        }
        if stop {
            self.stop();
        }
    }

    fn drop_target(&mut self, ui: &mut Ui, full: Rect) {
        let (over, dropped) = ui.input(|i| {
            let files: Vec<PathBuf> = i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect();
            (!i.raw.hovered_files.is_empty(), files)
        });
        if over {
            ui.painter().rect_stroke(full.shrink(8.0), 22.0, Stroke::new(4.0, BLUE), StrokeKind::Inside);
        }
        self.take(dropped);
    }

    fn keys(&mut self, ctx: &egui::Context) {
        let typing = ctx.memory(|m| m.focused().is_some());
        let (open, space) =
            ctx.input_mut(|i| (i.consume_key(egui::Modifiers::COMMAND, egui::Key::O), !typing && i.key_pressed(egui::Key::Space)));
        if open && self.job.is_none() {
            self.choose_file();
        }
        if space {
            self.playing = !self.playing;
        }
        if !typing && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            match (self.system.is_some(), self.watching) {
                (true, _) => self.system = None,
                (_, true) if self.job.is_none() => self.watching = false,
                _ => {}
            }
        }
    }
}

const FOOT: f32 = 100.0;

impl eframe::App for Studio {
    fn on_exit(&mut self) {
        self.job = None;
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.collect();
        self.keys(&ui.ctx().clone());
        let full = ui.max_rect();
        if self.watching {
            self.film_page(ui, full);
        } else {
            self.stage(ui, full);
        }
        if self.scene.is_none() && self.photo.is_none() && self.system.is_none() {
            self.welcome_page(ui, full);
        }
        self.top_bar(ui, full);
        self.language(ui, full);
        if self.scene.is_some() {
            self.version_list(ui, full);
            if self.photo.is_none() && self.system.is_none() && !self.watching {
                self.play_bar(ui, full);
            }
        }
        self.panel(ui, full);
        self.messages(ui, full);
        self.drop_target(ui, full);
    }
}

/// As long as wanted, or the nearest number of whole loops, so the film can repeat without a jump.
fn film_job(input: &Path, output: &Path, clip: Option<&(String, f32)>, form: FilmForm) -> Result<rig::FilmJob> {
    let [width, height] = form.size;
    let mut job = serde_json::json!({ "input": input, "output": output, "seconds": form.seconds, "sweep": form.turn,
        "width": width, "height": height });
    if let Some((clip, length)) = clip {
        job["clip"] = clip.as_str().into();
        job["seconds"] = (length * (form.seconds / length).round().max(1.0)).into();
    }
    Ok(serde_json::from_value(job)?)
}

/// Makes `output` from a description: what `sculpt`, `paint`, Sculta and `export` do.
fn build(plan: &Path, output: &Path) -> Result<()> {
    match plan.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
        "sculta" => {
            let said = pack::tool(
                "sculta",
                &["eval".as_ref(), "--strict".as_ref(), "--scene".as_ref(), "--out".as_ref(), output.as_os_str(), plan.as_os_str()],
            )?;
            ensure!(output.is_file(), "{}", said.lines().last().unwrap_or("Sculta wrote no model"));
        }
        "trlvox" => {
            let export = run::ExportParams { faces: 500_000, preview: false, ..Default::default() };
            run::export(&run::ExportJob { raw: plan.into(), output: Some(output.into()), export })?;
        }
        _ => {
            let json = read_json(plan).context(t("The JSON file cannot be read"))?;
            if json["parts"].is_array() {
                run::sculpt(plan, Some(output.into()), false)?;
            } else if json["models"].is_array() && json["views"].is_array() {
                run::paint(plan, Some(output.into()), false)?;
            } else {
                bail!("{}", t("This JSON describes neither a sculpture nor a painting"));
            }
        }
    }
    Ok(())
}

fn missing_tool(names: &[&str]) -> Option<String> {
    names.iter().find(|n| setup::find_tool(n).is_none()).map(|n| fill("{0} is not installed", &[n]))
}

fn frames_done(f: &Film) -> String {
    fill("Frame {0} of {1}", &[&f.count().to_string(), &f.total.to_string()])
}

/// The last event of a process in words, and how many percent are done.
fn progress(p: &Value) -> Option<(String, f64)> {
    if let Some(stage) = p["stage"].as_str() {
        let percent = p["percent"].as_f64().unwrap_or(0.0);
        return Some((format!("{}, {percent:.0}%", t(stage_name(stage))), percent));
    }
    let file = p["file"].as_str().filter(|_| p["type"] == "download")?;
    let (done, total) = (p["bytes"].as_u64()?, p["total_bytes"].as_u64().unwrap_or(0));
    let file = file.rsplit('/').next().unwrap_or(file);
    if total == 0 {
        return Some((file.into(), 0.0));
    }
    Some((fill("{0}: {1} of {2}", &[file, &mb(done), &mb(total)]), 100.0 * done as f64 / total as f64))
}

fn name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into()
}

fn stem(p: &Path) -> String {
    p.file_stem().unwrap_or_default().to_string_lossy().into()
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn show_in_finder(path: &Path) {
    let _ = Command::new("open").arg("-R").arg(path).stderr(Stdio::null()).status();
}

/// The clips `trellis rig` makes have names of their own; others keep what the file says.
fn clip_name(name: &str) -> &str {
    match name {
        "walk" => t("Walk"),
        "idle" => t("Idle"),
        other => other,
    }
}

fn stage_name(stage: &str) -> &str {
    match stage {
        "encode" => "Reading the photo",
        "structure" => "Laying out the structure",
        "shape" => "Shaping",
        "shape 1024" => "Sharpening the shape",
        "texture" => "Colouring",
        "decode" => "Decoding",
        "export" => "Making the mesh and textures",
        other => other,
    }
}

/// Reads a model and puts it on the GPU, with its clips if it has any.
fn load(gpu: &Gpu, path: &Path) -> Result<(Model, Scene, Clips)> {
    let model = Model::load(path)?;
    let glb = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb"));
    // A clip that cannot be played is no reason not to show the model.
    let puppet = if glb { File::read(path).and_then(|f| Puppet::new(f, &model)).unwrap_or_default() } else { None };
    let puppet = puppet.filter(|p| (0..p.clips.len()).all(|k| p.pose(k, 0.0).is_ok()));
    let clips = puppet.as_ref().map(|p| p.clips.clone()).unwrap_or_default();
    let scene = Scene::new(gpu, &model, puppet)?;
    Ok((model, scene, clips))
}

/// `files` are the results of the job; without any, the opened file itself.
fn version(gpu: &Gpu, origin: Origin, main: PathBuf, files: Vec<PathBuf>, took: Option<Duration>) -> Result<Done> {
    let (model, scene, clips) = load(gpu, &main)?;
    let files = if files.is_empty() { vec![main.clone()] } else { files };
    let files = files.into_iter().map(|path| Ok(FileEntry { bytes: std::fs::metadata(&path)?.len(), path })).collect::<Result<_>>()?;
    let info = trellis_mesh::edit::inspect(model);
    let took = took.map(|t| lang::decimal(t.as_secs_f32()));
    Ok(Done::Version(Box::new(Version { origin, main, files, info, clips, picture: None }), Box::new(scene), took))
}
