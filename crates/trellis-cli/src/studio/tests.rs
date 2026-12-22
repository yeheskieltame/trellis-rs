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
    h.state_mut().photo.as_mut().unwrap().ready = [true, true];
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
    press(&mut h, "Buat model 3D");
    std::thread::sleep(Duration::from_millis(700));
    h.run_steps(30);
    picture(&mut h, "11-generating");
    finish(&mut h);
    assert_eq!(name(&h.state().versions[0].main), "front.glb");
    press(&mut h, "Rapikan");
    h.run_steps(20);
    picture(&mut h, "12-repair-id");
    press(&mut h, "Ekspor");
    h.run_steps(20);
    picture(&mut h, "13-export-id");
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn a_film_is_made_of_whole_loops() {
    let clip = ("walk".to_string(), 1.13);
    let job = film_job(Path::new("a.glb"), Path::new("b.mp4"), Some(&clip)).unwrap();
    assert!((job.seconds / 1.13 - 5.0).abs() < 1e-3);
    assert!(film_job(Path::new("a.glb"), Path::new("b.mp4"), None).is_ok());
}
