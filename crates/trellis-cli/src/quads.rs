//! `edit --quads`: Hullyeah lays quads over the surface. How well that goes depends on how dense the mesh is
//! and on what counts as a crease, and differs from model to model. So it runs with several settings at
//! once and the best layout wins.

use std::ffi::OsStr;
use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result};
use trellis_mesh::mesh::Mesh;
use trellis_mesh::quads::{Quads, Quality};
use trellis_mesh::{clean, simplify};

use crate::pack::{tempfile, tool};

/// Triangles of the mesh it works on; it takes 24,000 at most.
const INPUTS: [usize; 3] = [6_000, 12_000, 20_000];
/// Degrees that make a crease.
const ANGLES: [u32; 2] = [45, 60];

struct Layout {
    cost: f32,
    /// Triangles it was made from.
    input: usize,
    quads: Quads,
}

/// Lower is better. Being off the wanted number weighs as much as irregular points do.
fn cost(q: &Quality, wanted: usize) -> f32 {
    let off = (q.quads as f32 / wanted as f32).ln().abs();
    off + q.irregular + 2.0 * q.skewed + (20.0 * q.open_edges as f32 / q.quads as f32).min(1.0)
}

pub fn lay_out(mesh: &Mesh, wanted: usize) -> Result<Quads> {
    let mut smooth = mesh.clone();
    clean::smooth(&mut smooth, 5);
    let mut best = try_all(&smooth, &INPUTS.map(|input| (input, wanted)), wanted).context(
        "quads need Hullyeah with quad retopology, which its release 0.4.0 does not have yet: run `cargo xtask tools` in the trellis-rs folder",
    )?;
    // It does not always listen to the number. Too many: then the input decides how many come out. Too few:
    // it left out its last step, which doubles them, and takes it again somewhere above.
    let much = best.quads.faces.len() as f32 / wanted as f32;
    let again = if much > 1.4 {
        let input = (best.input as f32 / much) as usize;
        try_all(&smooth, &[(input.max(300), wanted), ((input * 3 / 2).max(300), wanted)], wanted)
    } else if much < 0.7 {
        try_all(&smooth, &[1.25, 1.45, 1.7, 2.0].map(|k| (INPUTS[0], (wanted as f32 * k) as usize)), wanted)
    } else {
        return Ok(best.quads);
    };
    if let Ok(other) = again {
        if other.cost < best.cost {
            best = other;
        }
    }
    Ok(best.quads)
}

/// Makes layouts from inputs of so many triangles, asking for so many quads, and returns the best one.
fn try_all(mesh: &Mesh, inputs: &[(usize, usize)], wanted: usize) -> Result<Layout> {
    let results: Vec<Result<Layout>> = std::thread::scope(|s| {
        let of_input = inputs.iter().map(|&(faces, ask)| s.spawn(move || try_input(mesh, faces, wanted, ask))).collect::<Vec<_>>();
        of_input.into_iter().flat_map(|r| r.join().unwrap_or_else(|_| vec![Err(anyhow::anyhow!("stopped on an internal error"))])).collect()
    });
    let (good, bad): (Vec<_>, Vec<_>) = results.into_iter().partition(Result::is_ok);
    let best = good.into_iter().flatten().min_by(|a, b| a.cost.total_cmp(&b.cost));
    best.ok_or_else(|| bad.into_iter().find_map(Result::err).unwrap_or_else(|| anyhow::anyhow!("no layout")))
}

fn try_input(mesh: &Mesh, faces: usize, wanted: usize, ask: usize) -> Vec<Result<Layout>> {
    let mut m = mesh.clone();
    simplify::simplify_with(&mut m, faces, true);
    clean::make_watertight(&mut m);
    let path = tempfile("in.obj");
    if let Err(e) = std::fs::write(&path, obj(&m)) {
        return vec![Err(e.into())];
    }
    let results = std::thread::scope(|s| {
        let path = &path;
        let runs = ANGLES.map(|angle| s.spawn(move || try_one(path, faces, angle, wanted, ask)));
        runs.into_iter().map(|r| r.join().unwrap_or_else(|_| Err(anyhow::anyhow!("stopped on an internal error")))).collect()
    });
    let _ = std::fs::remove_file(&path);
    results
}

fn try_one(path: &Path, input: usize, angle: u32, wanted: usize, ask: usize) -> Result<Layout> {
    let out = tempfile("quads.obj");
    // It splits every quad of its first layout in the end, which about doubles the number.
    let half = (ask / 2).max(6);
    let script = format!("weld() | fix_normals() | quadrify(angle={angle}, retopo=true, all_quads=true, quads={half})");
    let word = OsStr::new;
    let said = tool(
        "hullyeah",
        &[
            word("eval"),
            word("--no-strict"),
            word("--quiet"),
            word("--in"),
            path.as_os_str(),
            word("-e"),
            word(&script),
            word("--obj"),
            out.as_os_str(),
        ],
    )?;
    let text = std::fs::read_to_string(&out).with_context(|| format!("hullyeah wrote no quads: {}", said.trim()))?;
    let _ = std::fs::remove_file(&out);
    let mut quads = Quads::from_obj(&text)?;
    quads.close();
    let q = quads.quality();
    tracing::info!("quads from {input} triangles at {angle} degrees: {q:?}");
    Ok(Layout { cost: cost(&q, wanted), input, quads })
}

fn obj(m: &Mesh) -> String {
    let mut s = String::with_capacity(m.vertices.len() * 60);
    for v in &m.vertices {
        let _ = writeln!(s, "v {} {} {}", v[0], v[1], v[2]);
    }
    for f in &m.faces {
        let _ = writeln!(s, "f {} {} {}", f[0] + 1, f[1] + 1, f[2] + 1);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clean_layout_of_the_wanted_size_wins() {
        let q = |quads, irregular, skewed, open_edges| cost(&Quality { quads, irregular, skewed, open_edges }, 5000);
        let good = q(5100, 0.12, 0.0, 0);
        assert!(good < q(5100, 0.12, 0.0, 40) && good < q(26_000, 0.1, 0.0, 0) && good < q(5000, 0.6, 0.4, 0));
    }
}
