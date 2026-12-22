//! Times dual-grid extraction and hole filling on a saved decoder output.
//! `cargo run --release -p trellis-mesh --example extract_bench -- parity/data/blob.trlvox [dump_dir]`
//! With `dump_dir`, writes raw f32 vertices / u32 faces before and after `fill_holes`.

use std::path::Path;
use std::time::Instant;

use trellis_mesh::{extract, holes, VoxelOutput, MAX_HOLE_PERIMETER};

fn dump(dir: &Path, tag: &str, m: &trellis_mesh::Mesh) -> anyhow::Result<()> {
    std::fs::write(dir.join(format!("{tag}_vertices.bin")), bytemuck::cast_slice(&m.vertices))?;
    std::fs::write(dir.join(format!("{tag}_faces.bin")), bytemuck::cast_slice(&m.faces))?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let raw = VoxelOutput::load(Path::new(&args[1]))?;
    let dir = args.get(2).map(Path::new);

    let t = Instant::now();
    let mut m = extract::dual_grid_to_mesh(&raw);
    let t_extract = t.elapsed();
    if let Some(d) = dir {
        dump(d, "extract", &m)?;
    }
    let faces = m.faces.len();
    let t = Instant::now();
    let filled = holes::fill_holes(&mut m, MAX_HOLE_PERIMETER);
    let t_fill = t.elapsed();
    if let Some(d) = dir {
        dump(d, "filled", &m)?;
    }
    println!(
        "{} voxels (G={}): {faces} faces in {:.1} ms; fill_holes: {filled} holes -> {} vertices, {} faces in {:.1} ms",
        raw.len(),
        raw.resolution,
        t_extract.as_secs_f64() * 1e3,
        m.vertices.len(),
        m.faces.len(),
        t_fill.as_secs_f64() * 1e3
    );
    Ok(())
}
