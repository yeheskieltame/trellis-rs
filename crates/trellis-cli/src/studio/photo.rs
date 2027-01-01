//! The page that makes a model: from one photo with TRELLIS.2, or from the outlines in up to four pictures
//! without any AI model.

use trellis_core::models::ModelFile;
use trellis_core::pipeline::PipelineType;

use super::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Way {
    Model,
    Outlines,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Quality {
    High,
    Turbo,
    Fast,
    /// Pixal3D.
    Camera,
}

const QUALITIES: [Quality; 4] = [Quality::High, Quality::Turbo, Quality::Fast, Quality::Camera];

/// What is still to download.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(super) struct Ready {
    /// Gigabytes for each of [`QUALITIES`], 0 when it can start.
    pub gb: [f32; 4],
    /// Fast has the turbo models. Without them it takes the original ones if those are here.
    pub fast_turbo: bool,
}

impl Quality {
    fn pipeline(self) -> (PipelineType, &'static str) {
        match self {
            Quality::High | Quality::Turbo => (PipelineType::Cascade1024, "1024_cascade"),
            Quality::Fast => (PipelineType::P512, "512"),
            Quality::Camera => (PipelineType::Pixal3d, "pixal3d"),
        }
    }

    fn index(self) -> usize {
        QUALITIES.iter().position(|q| *q == self).unwrap_or(0)
    }

    /// Arguments that download what it needs.
    pub fn setup(self) -> Vec<OsString> {
        let turbo = matches!(self, Quality::Turbo | Quality::Fast).then_some("--turbo");
        ["setup", "--pipeline", self.pipeline().1].into_iter().chain(turbo).map(OsString::from).collect()
    }
}

/// About how much a list of files is to download.
fn gigabytes(files: &[ModelFile]) -> f32 {
    let one = |m: &ModelFile| match m.file {
        f if !f.ends_with(".safetensors") => 0.0,
        f if m.repo.contains("Pixal3D") && f.contains("flow") => 5.4,
        f if f.contains("flow") => 2.6,
        f if f.contains("dec_next") => 0.95,
        _ if m.repo.contains("dinov3") => 1.2,
        _ => 0.3,
    };
    files.iter().map(one).sum()
}

impl Ready {
    pub fn look() -> Self {
        let gb = |q: Quality, turbo| gigabytes(&setup::missing(q.pipeline().0, turbo));
        let (turbo, original) = (gb(Quality::Fast, true), gb(Quality::Fast, false));
        let fast = if original == 0.0 { 0.0 } else { turbo };
        Self { gb: [gb(Quality::High, false), gb(Quality::Turbo, true), fast, gb(Quality::Camera, false)], fast_turbo: turbo == 0.0 }
    }

    pub fn of(&self, q: Quality) -> f32 {
        self.gb[q.index()]
    }
}

pub(super) struct Picture {
    pub path: PathBuf,
    pub texture: egui::TextureHandle,
}

/// Places of the pictures: front, right side, back, left side.
const FRONT: usize = 0;
const RIGHT: usize = 1;
const BACK: usize = 2;
const LEFT: usize = 3;

pub(super) struct Photo {
    /// The first one is always there.
    pub sides: [Option<Picture>; 4],
    pub way: Way,
    pub quality: Quality,
    pub ready: Ready,
    pub height: String,
    pub square: f32,
    /// Without a side picture, share of the width; 0 leaves it to the outline.
    pub depth: f32,
    pub more: bool,
    pub seed: String,
    pub fov: String,
    pub faces: String,
    pub texture: u32,
    pub close: bool,
    pub normal_map: bool,
    pub occlusion: bool,
    pub raw: bool,
    /// What to do with the model right away.
    pub skeleton: bool,
    pub film: bool,
    /// Why there can be no film.
    pub no_film: Option<String>,
}

/// Which side a file shows, going by its name.
fn side_of(path: &Path) -> Option<usize> {
    let name = stem(path).to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    match () {
        _ if has(&["front", "depan"]) => Some(FRONT),
        _ if has(&["back", "belakang"]) => Some(BACK),
        _ if has(&["left", "kiri"]) => Some(LEFT),
        _ if has(&["right", "kanan", "side", "samping"]) => Some(RIGHT),
        _ => None,
    }
}

/// Puts files where their names say, the others where there is room. There is always a front, and it comes
/// first.
fn sort_sides(files: Vec<PathBuf>, mut taken: [bool; 4]) -> Vec<(usize, PathBuf)> {
    let mut out = Vec::new();
    let mut rest = Vec::new();
    for f in files {
        match side_of(&f).filter(|k| !out.iter().any(|(o, _)| o == k)) {
            Some(k) => {
                taken[k] = true;
                out.push((k, f));
            }
            None => rest.push(f),
        }
    }
    for f in rest {
        let Some(k) = taken.iter().position(|t| !t) else { break };
        taken[k] = true;
        out.push((k, f));
    }
    if let (false, Some(first)) = (taken[FRONT], out.first_mut()) {
        first.0 = FRONT;
    }
    out.sort_by_key(|o| o.0);
    out
}

fn whole<T: std::str::FromStr>(s: &str, what: &'static str) -> Result<Option<T>> {
    match s.replace([',', '.', ' '], "") {
        s if s.is_empty() => Ok(None),
        s => Ok(Some(s.parse().ok().context(t(what).to_string())?)),
    }
}

fn decimal_number(s: &str, what: &'static str) -> Result<Option<f32>> {
    match s.trim().replace(',', ".") {
        s if s.is_empty() => Ok(None),
        s => Ok(Some(s.parse::<f32>().ok().filter(|x| x.is_finite() && *x > 0.0).context(t(what).to_string())?)),
    }
}

impl Photo {
    pub fn new(ctx: &egui::Context, path: PathBuf) -> Result<Self> {
        let no_film = missing_tool(&["jolteon", "ffmpeg"]);
        let front = Picture::open(ctx, path)?;
        let ready = Ready::look();
        Ok(Self {
            sides: [Some(front), None, None, None],
            way: Way::Model,
            quality: Quality::High,
            ready,
            height: String::new(),
            square: 0.0,
            depth: 0.0,
            more: false,
            seed: String::new(),
            fov: String::new(),
            faces: String::new(),
            texture: 0,
            close: false,
            normal_map: false,
            occlusion: false,
            raw: false,
            skeleton: true,
            film: no_film.is_none(),
            no_film,
        })
    }

    fn path(&self, side: usize) -> Option<PathBuf> {
        self.sides[side].as_ref().map(|p| p.path.clone())
    }

    pub fn front(&self) -> PathBuf {
        self.path(FRONT).unwrap_or_default()
    }

    /// The command line that makes the model.
    pub fn arguments(&self, main: &Path) -> Result<Vec<OsString>> {
        let fast = self.quality == Quality::Fast;
        let faces: usize = whole(&self.faces, "Triangles must be a whole number")?.unwrap_or(if fast { 200_000 } else { 500_000 });
        ensure!(faces >= 1000, "{}", t("At least 1,000 triangles"));
        let texture = if self.texture > 0 {
            self.texture
        } else if fast {
            2048
        } else {
            4096
        };
        let seed: u64 = whole(&self.seed, "The variation must be a whole number")?.unwrap_or(42);
        let mut args: Vec<OsString> = vec!["generate".into(), self.front().into(), "-o".into(), main.into()];
        let mut add = |words: &[&str]| args.extend(words.iter().map(OsString::from));
        add(&["--pipeline", self.quality.pipeline().1, "--faces", &faces.to_string(), "--texture-size", &texture.to_string()]);
        add(&["--seed", &seed.to_string(), "--no-preview"]);
        if self.quality == Quality::Turbo || (fast && self.ready.fast_turbo) {
            add(&["--turbo"]);
        }
        if self.quality == Quality::Camera {
            if let Some(fov) = decimal_number(&self.fov, "The field of view must be a number")? {
                add(&["--fov", &fov.to_string()]);
            }
        }
        if self.close {
            add(&["--close", "3"]);
        }
        if self.normal_map {
            add(&["--normal-map"]);
        }
        if self.occlusion {
            add(&["--ao"]);
        }
        // Without its hidden side a figure shows holes as soon as it moves.
        if self.skeleton {
            add(&["--keep-hidden"]);
        }
        if self.raw {
            args.extend(["--save-raw".into(), main.with_extension("trlvox").into()]);
        }
        Ok(args)
    }

    /// The job that cuts the model out of the outlines.
    pub fn outlines(&self, output: &Path) -> Result<run::CarveJob> {
        let side = self.sides[RIGHT].is_some() || self.sides[LEFT].is_some();
        let faces: usize = whole(&self.faces, "Triangles must be a whole number")?.unwrap_or(20_000);
        ensure!(faces >= 1000, "{}", t("At least 1,000 triangles"));
        Ok(run::CarveJob {
            output: Some(output.into()),
            carve: trellis_mesh::carve::Carve {
                front: self.front(),
                right: self.path(RIGHT),
                back: self.path(BACK),
                left: self.path(LEFT),
                height: decimal_number(&self.height, "The height must be a number")?.unwrap_or(1.0),
                depth: (!side && self.depth > 0.0).then_some(self.depth),
                square: self.square,
                faces,
                texture_size: if self.texture > 0 { self.texture } else { 2048 },
            },
        })
    }
}

impl Picture {
    fn open(ctx: &egui::Context, path: PathBuf) -> Result<Self> {
        let i = image::open(&path)?.thumbnail(640, 640).into_rgba8();
        let picture = egui::ColorImage::from_rgba_unmultiplied([i.width() as usize, i.height() as usize], i.as_raw());
        Ok(Self { texture: ctx.load_texture(name(&path), picture, Default::default()), path })
    }
}

impl Studio {
    /// One photo opens the page; several, or one more while outlines are asked for, are sides of one thing.
    pub(super) fn open_photos(&mut self, files: Vec<PathBuf>) {
        let adding = self.photo.as_ref().is_some_and(|p| p.way == Way::Outlines);
        let taken = match &self.photo {
            Some(p) if adding => std::array::from_fn(|k| p.sides[k].is_some()),
            _ => {
                self.photo = None;
                [false; 4]
            }
        };
        let several = files.len() > 1;
        for (k, path) in sort_sides(files, taken) {
            let done = match &mut self.photo {
                Some(p) => Picture::open(&self.ctx, path).map(|i| p.sides[k] = Some(i)),
                _ => Photo::new(&self.ctx, path).map(|p| self.photo = Some(p)),
            };
            if let Err(e) = done {
                return self.fail(t("The photo cannot be opened").into(), e);
            }
        }
        if let (true, Some(p)) = (several, &mut self.photo) {
            p.way = Way::Outlines;
        }
        (self.watching, self.system, self.toast) = (false, None, None);
    }

    fn choose_side(&mut self, side: usize) {
        let Some(path) = rfd::FileDialog::new().add_filter(t("Photo"), &PHOTOS).pick_file() else { return };
        match Picture::open(&self.ctx, path) {
            Ok(i) => {
                if let Some(p) = &mut self.photo {
                    p.sides[side] = Some(i);
                }
            }
            Err(e) => self.fail(t("The photo cannot be opened").into(), e),
        }
    }

    pub(super) fn generate(&mut self) {
        let Some(photo) = &self.photo else { return };
        let title = "Making the 3D model";
        let made = self.new_dir().and_then(|dir| {
            let main = dir.join(photo.front().file_stem().unwrap_or_default()).with_extension("glb");
            Ok((photo.arguments(&main)?, dir, main))
        });
        let (args, dir, main) = match made {
            Ok(m) => m,
            Err(e) => return self.fail(t("Check the form").into(), format!("{e:#}")),
        };
        let mut plan = VecDeque::new();
        if photo.skeleton {
            plan.extend([Step::Lighten, Step::Skeleton]);
        }
        if photo.film {
            plan.push_back(Step::Film);
        }
        let mut files = vec![main.clone()];
        files.extend(photo.raw.then(|| main.with_extension("trlvox")));
        let gpu = self.viewer.gpu.clone();
        self.start_child(title, &dir, args, move || version(&gpu, Origin::Original, main, files, None));
        self.follow(plan);
    }

    pub(super) fn carve(&mut self) {
        let Some(photo) = &self.photo else { return };
        let job = self.new_dir().and_then(|dir| photo.outlines(&dir.join(stem(&photo.front())).with_extension("glb")));
        let job = match job {
            Ok(j) => j,
            Err(e) => return self.fail(t("Check the form").into(), format!("{e:#}")),
        };
        // It is light and closed already.
        let plan = [(photo.skeleton, Step::Skeleton), (photo.film, Step::Film)].into_iter().filter(|s| s.0).map(|s| s.1).collect();
        let gpu = self.viewer.gpu.clone();
        self.start(t("Cutting the shape from the outlines").into(), "", None, move || {
            let since = Instant::now();
            run::carve(&job, false)?;
            let main = job.output.unwrap_or_default();
            version(&gpu, Origin::Original, main.clone(), vec![main], Some(since.elapsed()))
        });
        self.follow(plan);
    }

    fn follow(&mut self, plan: VecDeque<Step>) {
        if self.job.is_some() {
            (self.steps, self.plan, self.missed) = (plan.len() + 1, plan, None);
        }
    }

    pub(super) fn photo_panel(&mut self, ui: &mut Ui, inner: Rect) {
        let busy = self.job.is_some().then_some("Wait for the running job");
        let Some(photo) = &mut self.photo else { return };
        ui.label(text(t("New 3D model"), 20.0, 640.0));
        ui.add_space(6.0);
        let ways = [(Way::Model, t("One photo")), (Way::Outlines, t("Front and side"))];
        segments(ui, "way", TRACK, Some(inner.width()), &ways, &mut photo.way);
        ui.add_space(6.0);
        let body = Rect::from_min_max(pos2(inner.left(), ui.cursor().top()), pos2(inner.right(), inner.bottom() - FOOT - 10.0));
        let mut side = None;
        ui.scope_builder(UiBuilder::new().max_rect(body), |ui| {
            ui.set_clip_rect(body.expand2(vec2(6.0, 0.0)));
            egui::ScrollArea::vertical().id_salt(photo.way as u8).auto_shrink(false).show(ui, |ui| {
                ui.set_width(inner.width());
                ui.spacing_mut().item_spacing.y = 8.0;
                match photo.way {
                    Way::Model => one_photo(ui, photo, body.height()),
                    Way::Outlines => side = outlines(ui, photo),
                }
                heading(ui, t("And then"));
                switch_row(ui, t("Skeleton and walk"), t("For a figure that stands on two or four legs"), &mut photo.skeleton);
                match &photo.no_film {
                    None => switch_row(ui, t("Film"), t("Six seconds, plays here when it is done"), &mut photo.film),
                    Some(why) => row(ui, t("Film"), why, |_| ()),
                }
                more(ui, photo);
                ui.add_space(8.0);
            });
        });
        let missing = photo.ready.of(photo.quality);
        let way = photo.way;
        let download = fill("Download the models, {0} GB", &[&format!("{:.0}", missing.max(1.0))]);
        let second = if self.scene.is_some() { t("Back to the model") } else { t("Cancel") };
        let (label, act): (&str, fn(&mut Self)) = match way {
            Way::Outlines => (t("Make 3D model"), Self::carve),
            Way::Model if missing == 0.0 => (t("Make 3D model"), Self::generate),
            Way::Model => (&download, |s| {
                if let Some(q) = s.photo.as_ref().map(|p| p.quality) {
                    s.download(q);
                }
            }),
        };
        self.footer(ui, inner, label, busy, act, second, |s| s.photo = None);
        match side {
            Some((k, false)) => self.choose_side(k),
            Some((k, true)) => {
                if let Some(p) = &mut self.photo {
                    p.sides[k] = None;
                }
            }
            None => {}
        }
    }
}

fn one_photo(ui: &mut Ui, photo: &mut Photo, room: f32) {
    let Some(front) = &photo.sides[FRONT] else { return };
    let (frame, _) = ui.allocate_exact_size(vec2(ui.available_width(), (room - 330.0).clamp(96.0, 230.0)), Sense::hover());
    ui.painter().rect_filled(frame, 18.0, WHITE);
    show(ui, &front.texture, frame, 18.0);
    heading(ui, t("Quality"));
    let options = [(Quality::High, t("High")), (Quality::Turbo, t("Turbo")), (Quality::Fast, t("Fast"))];
    segments(ui, "quality", TRACK, Some(ui.available_width()), &options, &mut photo.quality);
    let about = match photo.quality {
        Quality::High => "Sharpest detail, about 2 to 6 minutes",
        Quality::Turbo => "About half the time, the finest detail gets softer",
        Quality::Fast => "About a minute, less detail",
        Quality::Camera => "Pixal3D follows the camera of the photo. Experimental, and as slow as High",
    };
    ui.add(egui::Label::new(note(t(about))).wrap());
}

/// Four places for pictures. Returns the one that was pressed, and whether to empty it.
fn outlines(ui: &mut Ui, photo: &mut Photo) -> Option<(usize, bool)> {
    let mut pressed = None;
    let names = [t("Front"), t("Right side"), t("Back"), t("Left side")];
    let size = vec2((ui.available_width() - 8.0) / 2.0, 128.0);
    for pair in [[FRONT, RIGHT], [BACK, LEFT]] {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            for k in pair {
                let (card, r) = ui.allocate_exact_size(size, Sense::click());
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, names[k]));
                let warm = ui.ctx().animate_bool_with_time(r.id, r.hovered(), 0.12);
                let fill = if photo.sides[k].is_some() { WHITE } else { TRACK };
                ui.painter().rect(card, 16.0, fill, Stroke::new(1.0 + warm, if warm > 0.0 { BLUE } else { LINE }), StrokeKind::Inside);
                let picture = Rect::from_min_max(card.min + vec2(6.0, 6.0), card.max - vec2(6.0, 26.0));
                match &photo.sides[k] {
                    Some(p) => show(ui, &p.texture, picture, 10.0),
                    None => {
                        let c = picture.center();
                        for d in [vec2(9.0, 0.0), vec2(0.0, 9.0)] {
                            ui.painter().line_segment([c - d, c + d], Stroke::new(2.0, MUTED));
                        }
                    }
                }
                put(ui, card.center_bottom() - vec2(0.0, 7.0), Align2::CENTER_BOTTOM, names[k], 12.5, 560.0, INK);
                if r.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                    pressed = Some((k, false));
                }
                if k != FRONT && photo.sides[k].is_some() {
                    let at = Rect::from_center_size(card.right_top() + vec2(-16.0, 16.0), vec2(24.0, 24.0));
                    let x = ui.interact(at, ui.scope_id().with(("empty", k)), Sense::click());
                    x.widget_info(|| {
                        egui::WidgetInfo::labeled(egui::Role::Button, true, crate::studio::lang::fill("Remove {0}", &[names[k]]))
                    });
                    ui.painter().circle_filled(at.center(), 11.0, if x.hovered() { BAD } else { INK });
                    for d in [vec2(3.5, 3.5), vec2(3.5, -3.5)] {
                        ui.painter().line_segment([at.center() - d, at.center() + d], Stroke::new(1.8, WHITE));
                    }
                    if x.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        pressed = Some((k, true));
                    }
                }
            }
        });
    }
    let about = "Takes about a second and no AI model. Straight-on pictures with a plain light or transparent background. In the right side picture a figure looks to the right; one side is enough.";
    ui.add(egui::Label::new(note(t(about))).wrap());
    heading(ui, t("Shape"));
    row(ui, t("Height in metres"), "", |ui| number(ui, &mut photo.height, "1"));
    let amount = |ui: &mut Ui, value: &mut f32, most: f32| {
        ui.spacing_mut().slider_width = 112.0;
        ui.visuals_mut().selection.bg_fill = BLUE;
        ui.visuals_mut().widgets.inactive.bg_fill = TRACK;
        ui.add(egui::Slider::new(value, 0.0..=most).show_value(false).trailing_fill(true));
    };
    let about = match photo.square {
        s if s < 0.05 => t("Round, for people, animals and pots").into(),
        s if s > 0.95 => t("Square, for boxes and signs").into(),
        s => format!("{:.0}%", 100.0 * s),
    };
    row(ui, t("Edges"), &about, |ui| amount(ui, &mut photo.square, 1.0));
    if photo.sides[RIGHT].is_none() && photo.sides[LEFT].is_none() {
        let about = if photo.depth < 0.02 {
            t("As deep as the outline is round").into()
        } else {
            lang::fill("{0}% of the width", &[&format!("{:.0}", 100.0 * photo.depth)])
        };
        row(ui, t("Depth"), &about, |ui| amount(ui, &mut photo.depth, 1.5));
    }
    pressed
}

/// Settings most people never need, behind a switch.
fn more(ui: &mut Ui, photo: &mut Photo) {
    ui.add_space(6.0);
    switch_row(ui, t("More settings"), "", &mut photo.more);
    if !photo.more {
        return;
    }
    let ai = photo.way == Way::Model;
    if ai {
        row(ui, t("Variation"), t("Another number gives another model"), |ui| number(ui, &mut photo.seed, "42"));
    }
    let usual = match (ai, photo.quality) {
        (false, _) => 20_000,
        (true, Quality::Fast) => 200_000,
        _ => 500_000,
    };
    row(ui, t("Triangles"), "", |ui| number(ui, &mut photo.faces, &num(usual)));
    row(ui, t("Texture size"), "", |ui| {
        let options = [(0, t("Automatic")), (1024, "1024"), (2048, "2048"), (4096, "4096")];
        choice(ui, "photo texture", &options, &mut photo.texture);
    });
    if !ai {
        return;
    }
    switch_row(ui, t("Close small pits"), t("For hair, fur and feathers; fine creases get shallower"), &mut photo.close);
    switch_row(ui, t("Normal map"), t("Fine detail stays visible on a light mesh"), &mut photo.normal_map);
    switch_row(ui, t("Ambient occlusion"), t("Soft shade in folds and corners"), &mut photo.occlusion);
    switch_row(ui, t("Keep the raw data"), t("Open it later to make the mesh again with other settings"), &mut photo.raw);
    let mut camera = photo.quality == Quality::Camera;
    switch_row(ui, t("Follow the photo's camera"), t("Pixal3D, experimental"), &mut camera);
    match (camera, photo.quality) {
        (true, q) if q != Quality::Camera => photo.quality = Quality::Camera,
        (false, Quality::Camera) => photo.quality = Quality::High,
        _ => {}
    }
    if camera {
        row(ui, t("Field of view in degrees"), t("About 65 for a phone, 35 for a product photo"), |ui| number(ui, &mut photo.fov, "40"));
    }
}

/// A picture as large as fits into `frame`.
fn show(ui: &Ui, texture: &egui::TextureHandle, frame: Rect, round: f32) {
    let size = texture.resolution_vec2();
    let at = Rect::from_center_size(frame.center(), size * (frame.width() / size.x).min(frame.height() / size.y));
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    ui.painter().add(egui::epaint::RectShape::filled(at, round, Color32::WHITE).with_texture(texture.id(), uv));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_find_their_side() {
        let sort = |names: &[&str], taken| sort_sides(names.iter().map(PathBuf::from).collect(), taken).into_iter().collect::<Vec<_>>();
        let of = |v: Vec<(usize, PathBuf)>| v.into_iter().map(|(k, p)| (k, name(&p))).collect::<Vec<_>>();
        assert_eq!(
            of(sort(&["belakang.png", "robot samping.png", "robot depan.png"], [false; 4])),
            [(FRONT, "robot depan.png".into()), (RIGHT, "robot samping.png".into()), (BACK, "belakang.png".into())]
        );
        // Whatever stands alone is the front.
        assert_eq!(of(sort(&["side.png"], [false; 4])), [(FRONT, "side.png".into())]);
        // Without a telling name: the first is the front, then the free places in order.
        assert_eq!(of(sort(&["a.png", "b.png"], [false; 4])), [(FRONT, "a.png".into()), (RIGHT, "b.png".into())]);
        assert_eq!(of(sort(&["c.png"], [true, true, false, false])), [(BACK, "c.png".into())]);
        assert_eq!(sort(&["1.png", "2.png", "3.png", "4.png", "5.png"], [false; 4]).len(), 4);
    }

    #[test]
    fn the_command_line_says_what_the_page_says() {
        let _english = lang::in_language(false);
        let front = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/ranger/views/front.jpg");
        let mut p = Photo::new(&egui::Context::default(), front).unwrap();
        p.ready = Ready { gb: [0.0; 4], fast_turbo: true };
        let words = |p: &Photo| {
            p.arguments(Path::new("/x/a.glb"))
                .unwrap()
                .iter()
                .skip(4)
                .map(|a| a.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        };
        assert_eq!(words(&p), "--pipeline 1024_cascade --faces 500000 --texture-size 4096 --seed 42 --no-preview --keep-hidden");
        (p.quality, p.skeleton, p.raw, p.seed) = (Quality::Turbo, false, true, "7".into());
        assert_eq!(
            words(&p),
            "--pipeline 1024_cascade --faces 500000 --texture-size 4096 --seed 7 --no-preview --turbo --save-raw /x/a.trlvox"
        );
        (p.quality, p.raw, p.faces, p.close) = (Quality::Fast, false, "90.000".into(), true);
        assert_eq!(words(&p), "--pipeline 512 --faces 90000 --texture-size 2048 --seed 7 --no-preview --turbo --close 3");
        p.ready.fast_turbo = false;
        assert!(!words(&p).contains("--turbo"));
        (p.quality, p.fov, p.close) = (Quality::Camera, "35,5".into(), false);
        assert!(words(&p).starts_with("--pipeline pixal3d") && words(&p).ends_with("--fov 35.5"));
        p.seed = "abc".into();
        assert_eq!(p.arguments(Path::new("a.glb")).unwrap_err().to_string(), "The variation must be a whole number");
    }

    #[test]
    fn a_side_picture_replaces_the_depth() {
        let front = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/ranger/views/front.jpg");
        let ctx = egui::Context::default();
        let mut p = Photo::new(&ctx, front.clone()).unwrap();
        (p.depth, p.height, p.square) = (0.4, "1,8".into(), 0.5);
        let c = p.outlines(Path::new("a.glb")).unwrap().carve;
        assert_eq!((c.depth, c.height, c.square, c.faces), (Some(0.4), 1.8, 0.5, 20_000));
        p.sides[LEFT] = Some(Picture::open(&ctx, front).unwrap());
        assert_eq!(p.outlines(Path::new("a.glb")).unwrap().carve.depth, None);
        p.height = "-1".into();
        assert!(p.outlines(Path::new("a.glb")).is_err());
    }
}
