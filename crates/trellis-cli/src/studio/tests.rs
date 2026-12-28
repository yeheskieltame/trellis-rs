//! Runs the window without a screen: presses its buttons, waits for the real work and saves pictures in
//! `target/studio`. Needs a GPU, so it only runs when asked:
//! `cargo test --release -p trellis-cli studio -- --ignored`

use std::os::unix::fs::PermissionsExt;
use std::sync::MutexGuard;

use super::*;
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;

type Window = Harness<'static, Studio>;

/// A window with a folder of its own for results.
fn window(size: [f32; 2], id: bool) -> (Window, MutexGuard<'static, ()>, PathBuf) {
    let turn = lang::in_language(id);
    let mut h = Harness::builder()
        .with_size(size)
        .with_pixels_per_point(1.5)
        .with_max_steps(200)
        .wgpu()
        .build_eframe(|cc| Studio::new(cc).expect("the window opens"));
    lang::set(id);
    let home = std::env::temp_dir().join(format!("trellis-studio-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join("runs")).unwrap();
    std::fs::write(home.join("Rowan.glb"), ROWAN).unwrap();
    h.state_mut().runs = home.join("runs");
    h.run_steps(30);
    (h, turn, home)
}

fn picture(h: &mut Window, name: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/studio");
    std::fs::create_dir_all(&dir).unwrap();
    h.input_mut().events.push(egui::Event::PointerGone);
    h.run_steps(12);
    h.render().unwrap().save(dir.join(format!("{name}.png"))).unwrap();
}

/// Steps until the running job is over.
fn finish(h: &mut Window) {
    let since = Instant::now();
    while h.state().job.is_some() {
        assert!(since.elapsed().as_secs() < 60, "the job hangs");
        std::thread::sleep(Duration::from_millis(20));
        h.step();
    }
    h.run_steps(50);
}

fn press(h: &mut Window, label: &str) {
    h.get_by_label(label).click();
    h.run_steps(4);
}

#[test]
#[ignore = "needs a GPU"]
fn from_the_first_page_to_a_walking_figure() {
    let (mut h, _turn, home) = window([1280.0, 820.0], false);
    picture(&mut h, "1-welcome");

    press(&mut h, "Try it with Rowan");
    finish(&mut h);
    assert_eq!(h.state().versions[0].clips.len(), 2);
    picture(&mut h, "2-animate");
    h.state_mut().skeleton = true;
    h.state_mut().toast = None;
    h.run_steps(3);
    picture(&mut h, "3-skeleton");
    h.state_mut().skeleton = false;

    press(&mut h, "Repair");
    h.run_steps(20);
    picture(&mut h, "4-repair");
    h.state_mut().form.faces = "5000".into();
    press(&mut h, "Apply");
    finish(&mut h);
    let v = &h.state().versions[1];
    assert!(v.info.mesh.faces <= 5000 && v.clips.is_empty() && v.origin == Origin::Edit(1));
    h.state_mut().viewer.wire = true;
    h.state_mut().toast = None;
    h.run_steps(3);
    picture(&mut h, "5-polygons");
    h.state_mut().viewer.wire = false;

    press(&mut h, "Animate");
    h.run_steps(20);
    picture(&mut h, "6-before-rigging");
    press(&mut h, "Find the skeleton");
    finish(&mut h);
    assert!(h.state().toast.as_ref().is_some_and(|t| t.kind == Kind::Good), "{}", h.state().toast.as_ref().unwrap().text);
    assert_eq!(h.state().versions[2].origin, Origin::Rigged);

    press(&mut h, "Export");
    h.run_steps(20);
    picture(&mut h, "7-export");
    press(&mut h, "Original");
    finish(&mut h);
    assert_eq!(h.state().current, 0);
    assert_eq!(h.state().versions.len(), 3);

    // Nonsense in the form is said in words and leaves the versions alone.
    press(&mut h, "Repair");
    h.state_mut().form.size = "abc".into();
    press(&mut h, "Apply");
    assert!(h.state().job.is_none() && h.state().toast.as_ref().is_some_and(|t| t.kind == Kind::Bad));
    h.run_steps(20);
    picture(&mut h, "8-mistake");
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
#[ignore = "needs a GPU"]
fn a_photo_and_the_smallest_window() {
    let (mut h, _turn, home) = window([900.0, 600.0], false);
    picture(&mut h, "9-small-welcome");
    let photo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/ranger/views/front.jpg");
    h.state_mut().take(vec![photo]);
    h.run_steps(40);
    picture(&mut h, "10-photo");
    press(&mut h, "Cancel");
    assert!(h.state().photo.is_none());
    h.state_mut().take(vec!["notes.txt".into()]);
    assert!(h.state().toast.as_ref().is_some_and(|t| t.kind == Kind::Bad));
    std::fs::remove_dir_all(home).unwrap();
}

/// The generator is replaced by a script, so this tests the window and not the models.
#[test]
#[ignore = "needs a GPU"]
fn a_photo_becomes_a_model_or_says_why_not() {
    let (mut h, _turn, home) = window([1280.0, 820.0], true);
    let script = home.join("generate");
    let fake = |body: &str| {
        // generate <photo> -o <model> ... --progress-file <file>
        std::fs::write(&script, format!("#!/bin/sh\nout=$4\nfor last; do :; done\n{body}\n")).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    h.state_mut().exe = script.clone();
    let photo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/ranger/views/front.jpg");

    fake(r#"echo '{"ok":false,"error":{"message":"not enough memory"}}' > "$last""#);
    h.state_mut().take(vec![photo.clone()]);
    h.state_mut().photo.as_mut().unwrap().ready = [Some(true); 2];
    h.run_steps(20);
    press(&mut h, "Buat model 3D");
    finish(&mut h);
    assert_eq!(h.state().toast.as_ref().unwrap().text, "not enough memory");
    assert!(h.state().photo.is_some(), "the photo stays for another try");

    // Stopping ends the process too.
    let alive = home.join("alive");
    fake(&format!("echo '{{\"stage\":\"encode\",\"percent\":3}}' > \"$last\"; sleep 1.2; touch '{}'", alive.display()));
    press(&mut h, "Buat model 3D");
    h.run_steps(10);
    press(&mut h, "Hentikan");
    assert!(h.state().job.is_none());
    std::thread::sleep(Duration::from_millis(1600));
    assert!(!alive.exists(), "the generator still runs");

    fake(&format!(
        r#"echo '{{"stage":"texture","percent":62}}' > "$last"; sleep 1.5; cp '{}' "$out"; echo '{{"ok":true}}' > "$last""#,
        home.join("Rowan.glb").display()
    ));
    h.state_mut().photo.as_mut().unwrap().film = false;
    press(&mut h, "Buat model 3D");
    std::thread::sleep(Duration::from_millis(700));
    h.run_steps(30);
    picture(&mut h, "11-generating");
    // The lighter copy and the skeleton follow without another press.
    finish(&mut h);
    assert_eq!(name(&h.state().versions[0].main), "front.glb");
    let made: Vec<Origin> = h.state().versions.iter().map(|v| v.origin).collect();
    assert_eq!(made, [Origin::Original, Origin::Edit(1), Origin::Rigged]);
    assert!(h.state().versions[1].info.mesh.faces <= MOVING_FACES && !h.state().versions[2].clips.is_empty());
    assert!(h.state().plan.is_empty() && h.state().steps == 0);
    press(&mut h, "Rapikan");
    h.run_steps(20);
    picture(&mut h, "12-repair-id");
    press(&mut h, "Ekspor");
    h.run_steps(20);
    picture(&mut h, "13-export-id");
    std::fs::remove_dir_all(home).unwrap();
}

/// Needs Jolteon and ffmpeg too.
#[test]
#[ignore = "needs a GPU"]
fn a_picture_and_a_film_show_in_the_window() {
    let (mut h, _turn, home) = window([1280.0, 820.0], false);
    press(&mut h, "Try it with Rowan");
    finish(&mut h);
    h.state_mut().goal.yaw = -0.6;
    press(&mut h, "Export");
    h.run_steps(20);
    press(&mut h, "Make a picture");
    finish(&mut h);
    assert!(h.state().watching && h.state().screen.is_some());
    assert_eq!(name(&h.state().versions[0].files[1].path), "Rowan.png");
    picture(&mut h, "14-picture");
    h.get_all_by_label("Back to the model").next().unwrap().click();
    h.run_steps(4);
    assert!(!h.state().watching);

    // A film that is stopped leaves nothing behind.
    press(&mut h, "Make the film");
    let since = Instant::now();
    while h.state().film.as_ref().is_some_and(|f| f.count() < 3) {
        assert!(since.elapsed().as_secs() < 60, "no frames");
        std::thread::sleep(Duration::from_millis(50));
        h.step();
    }
    picture(&mut h, "15-filming");
    press(&mut h, "Stop");
    assert!(h.state().job.is_none() && h.state().film.is_none() && !h.state().watching);
    assert_eq!(h.state().versions[0].files.len(), 2);

    // A skeleton that cannot be found does not keep the film from being made. Rowan has one already.
    h.state_mut().steps = 3;
    h.state_mut().plan = [Step::Skeleton, Step::Film].into();
    h.state_mut().next_step();
    let since = Instant::now();
    while h.state().film.is_none() {
        assert!(since.elapsed().as_secs() < 60 && h.state().job.is_some(), "the film was not started");
        std::thread::sleep(Duration::from_millis(20));
        h.step();
    }
    assert!(h.state().missed.is_some() && h.state().plan.is_empty());
    h.run_steps(4);
    press(&mut h, "Stop");
    assert!(h.state().missed.is_none() && h.state().steps == 0);

    // A finished one plays; its frames are put in by hand, a real film takes minutes.
    let film = Film { path: home.join("Rowan.mp4"), total: 30, fps: 30.0, frames: Mutex::default(), stop: AtomicBool::new(false) };
    for k in 0..30 {
        film.keep(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/ranger/views").join(["front.jpg", "back.jpg"][k / 15]))
            .unwrap();
    }
    let s = h.state_mut();
    (s.film, s.watching, s.playing, s.film_time) = (Some(Arc::new(film)), true, false, 0.6);
    h.run_steps(5);
    assert_eq!(h.state().screen.as_ref().unwrap().0, 18);
    picture(&mut h, "16-film");
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
#[ignore = "needs a GPU"]
fn missing_models_are_downloaded_from_the_window() {
    let (mut h, _turn, home) = window([900.0, 600.0], false);
    let script = home.join("setup");
    let body = r#"[ "$1 $2 $3" = "setup --pipeline 1024_cascade" ] && [ "$4" != "--turbo" ] || exit 1
echo '{"type":"download","file":"a/flow.safetensors","bytes":1000000,"total_bytes":4000000}' > "$last"; sleep 1
echo '{"type":"result","ok":false}' > "$last""#;
    std::fs::write(&script, format!("#!/bin/sh\nfor last; do :; done\n{body}\n")).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    h.state_mut().exe = script;
    h.state_mut().take(vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/ranger/views/front.jpg")]);
    h.state_mut().photo.as_mut().unwrap().ready = [None, None];
    h.run_steps(40);
    press(&mut h, "Download the models, 15 GB");
    std::thread::sleep(Duration::from_millis(500));
    h.run_steps(20);
    picture(&mut h, "17-download");
    finish(&mut h);
    assert!(h.state().toast.as_ref().is_some_and(|t| t.kind == Kind::Good && t.title.contains("done")));
    assert!(h.state().photo.is_some());
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn progress_is_said_in_words() {
    let _english = lang::in_language(false);
    let say = |v| progress(&v);
    assert_eq!(say(serde_json::json!({"stage": "texture", "percent": 62.4})), Some(("Colouring, 62%".into(), 62.4)));
    let part = serde_json::json!({"type": "download", "file": "a/b.bin", "bytes": 1_000_000, "total_bytes": 4_000_000});
    assert_eq!(say(part), Some(("b.bin: 1 MB of 4 MB".into(), 25.0)));
    assert_eq!(say(serde_json::json!({"type": "download", "file": "a/b.bin", "bytes": 0})), Some(("b.bin".into(), 0.0)));
    assert_eq!(say(serde_json::json!({"ok": true})), None);
}

#[test]
fn a_film_is_made_of_whole_loops() {
    let clip = ("walk".to_string(), 1.13);
    let job = film_job(Path::new("a.glb"), Path::new("b.mp4"), Some(&clip)).unwrap();
    assert!((job.seconds / 1.13 - 5.0).abs() < 1e-3);
    assert!(film_job(Path::new("a.glb"), Path::new("b.mp4"), None).is_ok());
}
