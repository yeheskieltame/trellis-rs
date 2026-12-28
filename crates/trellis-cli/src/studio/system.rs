//! What is installed: models, companion tools, and the line that connects an agent.

use super::photo::{Quality, Ready};
use super::*;

pub(super) struct System {
    doctor: Value,
    ready: Ready,
}

/// The folder of the source, when this program was built there.
fn source() -> Option<PathBuf> {
    let exe = std::env::current_exe().and_then(|e| e.canonicalize()).ok()?;
    exe.ancestors().find(|d| d.join("crates/xtask").is_dir()).map(Path::to_path_buf)
}

/// The Hullyeah that `cargo xtask tools` builds makes quads, the released one does not.
pub(super) fn quads_ready() -> bool {
    setup::find_tool("hullyeah").is_some_and(|p| p.components().any(|c| c.as_os_str() == ".tools"))
}

impl System {
    pub fn look() -> Self {
        Self { doctor: setup::doctor(), ready: Ready::look() }
    }
}

impl Studio {
    pub(super) fn show_system(&mut self) {
        (self.system, self.watching) = (Some(System::look()), false);
    }

    /// Gets the models for a quality.
    pub(super) fn download(&mut self, quality: Quality) {
        match self.new_dir() {
            Ok(dir) => {
                let done = || Ok(Done::Files(t("Now the photo can become a 3D model").into()));
                self.start_child("Downloading the models", &dir, quality.setup(), done);
            }
            Err(e) => self.fail(fill("{0} failed", &[t("Downloading the models")]), e),
        }
    }

    /// `cargo xtask tools`, from the window.
    pub(super) fn build_tools(&mut self) {
        let title = t("Building the quad tool").to_string();
        let Some(dir) = source() else {
            return self.fail(fill("{0} failed", &[&title]), "This needs the trellis-rs folder. Run cargo xtask tools there.");
        };
        self.start(title, "", None, move || {
            let cargo = setup::find_tool("cargo").context(t("Rust is not installed. Get it from rustup.rs"))?;
            let out = Command::new(cargo).args(["xtask", "tools"]).current_dir(dir).stdin(Stdio::null()).output()?;
            let said = String::from_utf8_lossy(&out.stderr);
            ensure!(out.status.success(), "{}", said.lines().rfind(|l| !l.trim().is_empty()).unwrap_or("cargo failed"));
            Ok(Done::Files(t("Quads can be made now").into()))
        });
    }

    fn copy(&mut self, line: String) {
        self.ctx.copy_text(line);
        self.good(t("Copied").into(), t("Paste it into the Terminal and press Enter").into());
    }

    pub(super) fn system_panel(&mut self, ui: &mut Ui, inner: Rect) {
        let Some(system) = &self.system else { return };
        let busy = self.job.is_some().then(|| t("Wait for the running job"));
        ui.label(text(t("Models and tools"), 20.0, 640.0));
        let mac = &system.doctor["system"];
        let memory = lang::decimal(mac["memory_gb"].as_f64().unwrap_or(0.0) as f32);
        ui.label(note(format!("{}, {memory} GB", mac["chip"].as_str().unwrap_or("Mac"))));
        ui.add_space(4.0);
        let body = Rect::from_min_max(pos2(inner.left(), ui.cursor().top()), pos2(inner.right(), inner.bottom() - 52.0));
        let (mut get, mut copy, mut open, mut build) = (None, None, None, false);
        ui.scope_builder(UiBuilder::new().max_rect(body), |ui| {
            ui.set_clip_rect(body.expand2(vec2(6.0, 0.0)));
            egui::ScrollArea::vertical().id_salt("system").auto_shrink(false).show(ui, |ui| {
                ui.set_width(inner.width());
                ui.spacing_mut().item_spacing.y = 8.0;
                heading(ui, t("Models for photos"));
                let models = [
                    (Quality::High, t("High"), t("Sharpest detail")),
                    (Quality::Turbo, t("Turbo"), t("Half the time")),
                    (Quality::Fast, t("Fast"), t("About a minute")),
                    (Quality::Camera, "Pixal3D", t("Experimental")),
                ];
                for (quality, name, about) in models {
                    let missing = system.ready.of(quality);
                    if missing == 0.0 {
                        row(ui, name, about, |ui| ui.label(text(t("Ready"), 13.5, 560.0).color(BLUE)));
                        continue;
                    }
                    let about = format!("{about}, {:.0} GB", missing.max(1.0));
                    if row(ui, name, &about, |ui| button(ui, &fill("Get {0}", &[name]), Look::Line, vec2(0.0, 32.0), busy).clicked()) {
                        get = Some(quality);
                    }
                }
                if system.doctor["huggingface"]["token"] != true {
                    let about = "The models need a free Hugging Face account. Accept the DINOv3 license there, then run hf auth login in the Terminal.";
                    if advice(ui, t(about), Some(t("Open"))) {
                        open = Some("https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m".to_string());
                    }
                }

                heading(ui, t("Tools"));
                let tools = [
                    ("hullyeah", "Hullyeah", t("Collision shapes for games")),
                    ("jolteon", "Jolteon", t("Films and pictures")),
                    ("bonedry", "BoneDry", t("Moves animals, lets people stand")),
                    ("sculta", "Sculta", t("Opens Sculta scripts")),
                    ("ffmpeg", "FFmpeg", t("Joins the frames of a film")),
                ];
                for (tool, title, about) in tools {
                    let found = if tool == "ffmpeg" { setup::find_tool(tool).is_some() } else { !system.doctor["companions"][tool].is_null() };
                    let version = system.doctor["companions"][tool]["version"].as_str().unwrap_or("");
                    row(ui, title, about, |ui| {
                        if found {
                            ui.label(text(if version.is_empty() { t("Ready") } else { version }, 13.5, 560.0).color(BLUE));
                        } else if button(ui, &fill("Get {0}", &[title]), Look::Line, vec2(0.0, 32.0), None).clicked() {
                            match tool {
                                "ffmpeg" => copy = Some("brew install ffmpeg".to_string()),
                                _ => open = Some(format!("https://github.com/wrong-nebula/{tool}")),
                            }
                        }
                    });
                }
                if quads_ready() {
                    row(ui, t("Quads"), t("Rebuilds a surface from four sided faces"), |ui| ui.label(text(t("Ready"), 13.5, 560.0).color(BLUE)));
                } else {
                    build = row(ui, t("Quads"), t("Rebuilds a surface from four sided faces"), |ui| {
                        button(ui, t("Build it"), Look::Line, vec2(0.0, 32.0), busy).clicked()
                    });
                }

                heading(ui, t("Work with an agent"));
                let about = "Claude or Codex can use everything in this window by themselves. Copy the line, paste it into the Terminal.";
                ui.add(egui::Label::new(note(t(about))).wrap());
                let exe = std::env::current_exe().unwrap_or_default();
                let half = vec2((ui.available_width() - 8.0) / 2.0, 38.0);
                ui.horizontal(|ui| {
                    if button(ui, t("Line for Claude"), Look::Dark, half, None).clicked() {
                        copy = Some(format!("claude mcp add --scope user trellis -- \"{}\" mcp", exe.display()));
                    }
                    if button(ui, t("Line for Codex"), Look::Dark, half, None).clicked() {
                        copy = Some(format!("codex mcp add trellis -- \"{}\" mcp", exe.display()));
                    }
                });
                ui.add_space(8.0);
            });
        });
        let foot = Rect::from_min_max(pos2(inner.left(), inner.bottom() - 42.0), inner.max);
        let close =
            ui.scope_builder(UiBuilder::new().max_rect(foot), |ui| button(ui, t("Close"), Look::Line, foot.size(), None).clicked()).inner;
        if let Some(q) = get {
            self.download(q);
        }
        if let Some(line) = copy {
            self.copy(line);
        }
        if let Some(url) = open {
            self.ctx.open_url(egui::OpenUrl::new_tab(url));
        }
        if build {
            self.build_tools();
        }
        if close {
            self.system = None;
        }
    }
}
