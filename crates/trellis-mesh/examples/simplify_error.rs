//! Geometric error of simplification on the visible surface, in both directions.
use trellis_mesh::*;
fn rms(from: &[[f32; 3]], to: &Mesh) -> (f32, f32) {
    let mut d: Vec<f32> = bvh::Bvh::new(to).closest_many(from).iter().map(|h| h.dist).collect();
    let r = (d.iter().map(|x| x * x).sum::<f32>() / d.len() as f32).sqrt();
    d.sort_by(f32::total_cmp);
    (r, d[d.len() * 99 / 100])
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = VoxelOutput::load(a[1].as_ref()).unwrap();
    let o = decoded_mesh(&raw);
    let mut full = remesh::remesh_dual_contour(&o, &bvh::Bvh::new(&o), raw.resolution as u32, 1.0);
    simplify::simplify_with(&mut full, 1_000_000, false);
    let own = bvh::Bvh::new(&full);
    hidden::remove_hidden(&mut full, &own, 1e-5, false);
    let pts: Vec<_> = full.vertices.iter().step_by(3).copied().collect();
    for target in [200_000, 20_000, 5_000] {
        for optimal in [false, true] {
            let mut m = full.clone();
            let t = std::time::Instant::now();
            simplify::simplify_with(&mut m, target, optimal);
            let s = t.elapsed().as_secs_f32();
            let (out, p99) = rms(&pts, &m);
            let mid: Vec<_> =
                m.faces.iter().map(|f| std::array::from_fn(|k| f.iter().map(|&v| m.vertices[v as usize][k]).sum::<f32>() / 3.0)).collect();
            let (back, _) = rms(&mid, &full);
            let r = clean::report(&m);
            println!(
                "{target} optimal={optimal}: {} faces, {s:.2}s, rms {out:.2e} (p99 {p99:.2e}), back {back:.2e}, non-manifold {}, open {}",
                m.faces.len(),
                r.non_manifold_edges,
                r.open_edges
            );
        }
    }
}
