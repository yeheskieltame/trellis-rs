//! UV unwrap: degenerate removal, CuMesh chart clustering, flattening and packing, vertex normals
//! (spec §3.5, §3.6). The original flattens and packs with xatlas; this is our own.

mod charts;
mod flatten;
mod pack;

use std::time::Instant;

use crate::mesh::{cross, dot, norm, scale, sub, Mesh, UvMesh};
use rayon::prelude::*;

use charts::ChartParams;

/// `remove_degenerate_faces(abs=1e-24, rel=1e-12)` then order-preserving removal of unreferenced
/// vertices. Returns the cleaned mesh and, per kept vertex, its index in the input.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn remove_degenerate(mesh: &Mesh) -> (Mesh, Vec<u32>) {
    const ABS: f32 = 1e-24;
    const REL: f32 = 1e-12;
    let v = &mesh.vertices;
    let faces: Vec<[u32; 3]> = mesh
        .faces
        .par_iter()
        .copied()
        .filter(|t| {
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                return false;
            }
            let (p0, p1, p2) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
            let (e0, e1, e2) = (sub(p1, p0), sub(p2, p1), sub(p0, p2));
            let len = |e: [f32; 3]| dot(e, e).sqrt();
            let max_edge = len(e0).max(len(e1)).max(len(e2));
            let area = len(cross(e0, e1)) / 2.0;
            !(area < (REL * max_edge * max_edge).min(ABS))
        })
        .collect();
    let mut used = vec![false; v.len()];
    for t in &faces {
        for &i in t {
            used[i as usize] = true;
        }
    }
    let mut remap = vec![u32::MAX; v.len()];
    let mut keep = Vec::new();
    for (i, &u) in used.iter().enumerate() {
        if u {
            remap[i] = keep.len() as u32;
            keep.push(i as u32);
        }
    }
    let vertices = keep.iter().map(|&i| v[i as usize]).collect();
    let faces = faces.into_par_iter().map(|t| t.map(|i| remap[i as usize])).collect();
    (Mesh { vertices, faces }, keep)
}

/// CuMesh `compute_vertex_normals`: area-weighted sum of face crosses, normalised with rsqrt;
/// where the faces cancel out, the normal of the first one (which the original leaves unnormalised).
fn vertex_normals(m: &Mesh) -> Vec<[f32; 3]> {
    let crosses: Vec<[f32; 3]> = m
        .faces
        .par_iter()
        .map(|t| {
            let p0 = m.vertices[t[0] as usize];
            cross(sub(m.vertices[t[1] as usize], p0), sub(m.vertices[t[2] as usize], p0))
        })
        .collect();
    let mut sum = vec![[0f32; 3]; m.vertices.len()];
    let mut first = vec![u32::MAX; m.vertices.len()];
    for (fi, t) in m.faces.iter().enumerate() {
        let c = crosses[fi];
        for &i in t {
            let s = &mut sum[i as usize];
            *s = [s[0] + c[0], s[1] + c[1], s[2] + c[2]];
            if first[i as usize] == u32::MAX {
                first[i as usize] = fi as u32;
            }
        }
    }
    sum.par_iter()
        .zip(first.par_iter())
        .map(|(&n, &f0)| {
            let inv = 1.0 / dot(n, n).sqrt();
            let n = [n[0] * inv, n[1] * inv, n[2] * inv];
            if n[0].is_nan() && f0 != u32::MAX {
                let c = crosses[f0 as usize];
                scale(c, 1.0 / norm(c))
            } else {
                n
            }
        })
        .collect()
}

/// A flat chart: indices of its vertices in the mesh, their layout, and its faces.
struct Chart {
    verts: Vec<u32>,
    uv: Vec<[f32; 2]>,
    faces: Vec<[u32; 3]>,
}

/// Flattens the chart, or cuts it into flatter ones until that works.
fn flatten_or_cut(v: &[[f32; 3]], verts: &[u32], faces: &[[u32; 3]], cone: f32, quads: bool, out: &mut Vec<Chart>) {
    let positions: Vec<[f32; 3]> = verts.iter().map(|&i| v[i as usize]).collect();
    if let Some(uv) = flatten::flatten(&positions, faces) {
        out.push(Chart { verts: verts.to_vec(), uv, faces: faces.to_vec() });
        return;
    }
    // A quad that cannot be laid flat in one piece becomes two triangles after all.
    let quads = quads && faces.len() > 2;
    // A cone of zero leaves single triangles, which are always flat.
    let cone = if cone > 0.05 { 0.6 * cone } else { 0.0 };
    let parts = charts::compute_charts(&positions, faces, &ChartParams { cone_thresh: cone, quads, ..Default::default() });
    for i in 0..parts.count {
        let (vm, fs) = parts.chart(i);
        let vm: Vec<u32> = vm.iter().map(|&j| verts[j as usize]).collect();
        flatten_or_cut(v, &vm, fs, cone, quads, out);
    }
}

/// Splits the mesh into flat charts and packs them into a texture of `size x size` texels, at least two
/// texels apart.
pub fn unwrap_for(mesh: &Mesh, size: u32) -> UvMesh {
    unwrap_with(mesh, size, false)
}

/// [`unwrap_for`] a mesh in which every two triangles in a row are a quad (`quads`): no seam cuts through one.
pub fn unwrap_with(mesh: &Mesh, size: u32, quads: bool) -> UvMesh {
    let t0 = Instant::now();
    let (s, to_input) = remove_degenerate(mesh);
    if s.faces.is_empty() {
        return UvMesh::default();
    }
    // Without all its triangles the pairs no longer match.
    let quads = quads && s.faces.len() == mesh.faces.len();
    let params = ChartParams { quads, ..Default::default() };
    let clusters = charts::compute_charts(&s.vertices, &s.faces, &params);
    let t1 = Instant::now();
    let flat: Vec<Vec<Chart>> = (0..clusters.count)
        .into_par_iter()
        .map(|i| {
            let (vm, fs) = clusters.chart(i);
            let mut out = Vec::new();
            flatten_or_cut(&s.vertices, vm, fs, params.cone_thresh, quads, &mut out);
            out
        })
        .collect();
    let flat: Vec<Chart> = flat.into_iter().flatten().collect();
    let t2 = Instant::now();
    let packed = pack::pack(&flat, size as usize);
    let t3 = Instant::now();

    let mut vmap: Vec<u32> = Vec::with_capacity(s.vertices.len() * 2);
    let mut faces = Vec::with_capacity(s.faces.len());
    for c in &flat {
        let base = vmap.len() as u32;
        vmap.extend(&c.verts);
        faces.extend(c.faces.iter().map(|t| t.map(|j| j + base)));
    }
    let uvs: Vec<[f32; 2]> = packed.uvs.into_iter().flatten().collect();
    let normals_s = vertex_normals(&s);
    let vertices = vmap.par_iter().map(|&j| s.vertices[j as usize]).collect();
    let normals = vmap.par_iter().map(|&j| normals_s[j as usize]).collect();
    let vmap = vmap.into_iter().map(|j| to_input[j as usize]).collect();
    tracing::info!(
        "uv: {} faces, {} clusters in {:.2}s, {} charts flattened in {:.2}s, packed at {:.0} texels per unit in {:.2}s",
        faces.len(),
        clusters.count,
        (t1 - t0).as_secs_f32(),
        flat.len(),
        (t2 - t1).as_secs_f32(),
        packed.scale,
        (t3 - t2).as_secs_f32()
    );
    UvMesh { vertices, faces, uvs, normals, vmap }
}

/// [`unwrap_for`] a 4K texture.
pub fn unwrap(mesh: &Mesh) -> UvMesh {
    unwrap_for(mesh, 4096)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn uv_sphere(n_lat: u32, n_lon: u32, noise: f32) -> Mesh {
        let mut v = vec![[0.0, 0.0, 0.4]];
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        };
        for i in 1..n_lat {
            let th = std::f32::consts::PI * i as f32 / n_lat as f32;
            for j in 0..n_lon {
                let ph = 2.0 * std::f32::consts::PI * j as f32 / n_lon as f32;
                let bump = if noise > 0.0 { 0.05 * (5.0 * th).sin() * (7.0 * ph).sin() } else { 0.0 };
                let r = 0.4 * (1.0 + bump + noise * rnd());
                v.push([r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()]);
            }
        }
        v.push([0.0, 0.0, -0.4]);
        let ring = |i: u32, j: u32| 1 + (i - 1) * n_lon + j % n_lon;
        let south = v.len() as u32 - 1;
        let mut f = Vec::new();
        for j in 0..n_lon {
            f.push([0, ring(1, j), ring(1, j + 1)]);
            f.push([south, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)]);
        }
        for i in 1..n_lat - 1 {
            for j in 0..n_lon {
                let (a, b, c, d) = (ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1));
                f.push([a, c, d]);
                f.push([a, d, b]);
            }
        }
        Mesh::new(v, f)
    }

    fn torus(n: u32, m: u32) -> Mesh {
        let (big, small) = (0.3f32, 0.12f32);
        let mut v = Vec::new();
        for i in 0..n {
            let a = 2.0 * std::f32::consts::PI * i as f32 / n as f32;
            for j in 0..m {
                let b = 2.0 * std::f32::consts::PI * j as f32 / m as f32;
                let r = big + small * b.cos();
                v.push([r * a.cos(), r * a.sin(), small * b.sin()]);
            }
        }
        let id = |i: u32, j: u32| (i % n) * m + j % m;
        let mut f = Vec::new();
        for i in 0..n {
            for j in 0..m {
                f.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                f.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        Mesh::new(v, f)
    }

    /// Boundary faces of a voxel blob, quads split in two, vertices welded on the grid.
    fn voxel_blob(g: i32) -> Mesh {
        let filled = |x: i32, y: i32, z: i32| {
            if x < 0 || y < 0 || z < 0 || x >= g || y >= g || z >= g {
                return false;
            }
            let c = (g - 1) as f32 / 2.0;
            let (dx, dy, dz) = (x as f32 - c, y as f32 - c, z as f32 - c);
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            r < c * (0.75 + 0.2 * (dx * 0.7).sin() * (dy * 0.5).cos()) || (x == 1 && y == 1 && z == 1)
        };
        let mut index: HashMap<[i32; 3], u32> = HashMap::new();
        let mut v = Vec::new();
        let mut f = Vec::new();
        let mut vid = |p: [i32; 3], v: &mut Vec<[f32; 3]>| {
            *index.entry(p).or_insert_with(|| {
                v.push(p.map(|c| c as f32 / g as f32 - 0.5));
                v.len() as u32 - 1
            })
        };
        for x in 0..g {
            for y in 0..g {
                for z in 0..g {
                    if !filled(x, y, z) {
                        continue;
                    }
                    for axis in 0..3 {
                        for s in [-1i32, 1] {
                            let mut nb = [x, y, z];
                            nb[axis] += s;
                            if filled(nb[0], nb[1], nb[2]) {
                                continue;
                            }
                            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                            let mut base = [x, y, z];
                            if s > 0 {
                                base[axis] += 1;
                            }
                            let corner = |du: i32, dw: i32| {
                                let mut p = base;
                                p[u] += du;
                                p[w] += dw;
                                p
                            };
                            let q = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)].map(|p| vid(p, &mut v));
                            if s > 0 {
                                f.push([q[0], q[1], q[2]]);
                                f.push([q[0], q[2], q[3]]);
                            } else {
                                f.push([q[0], q[2], q[1]]);
                                f.push([q[0], q[3], q[2]]);
                            }
                        }
                    }
                }
            }
        }
        Mesh::new(v, f)
    }

    /// Pixels (at `res`) whose centre lies strictly inside more than one UV triangle.
    fn overlap_pixels(uv: &UvMesh, res: usize) -> (usize, usize) {
        let mut count = vec![0u8; res * res];
        for t in &uv.faces {
            let p = t.map(|i| {
                let q = uv.uvs[i as usize];
                [q[0] as f64 * res as f64, q[1] as f64 * res as f64]
            });
            let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
            if area == 0.0 {
                continue;
            }
            let sgn = area.signum();
            let x0 = p.iter().map(|q| q[0]).fold(f64::MAX, f64::min).floor().max(0.0) as usize;
            let x1 = (p.iter().map(|q| q[0]).fold(f64::MIN, f64::max).ceil() as usize).min(res);
            let y0 = p.iter().map(|q| q[1]).fold(f64::MAX, f64::min).floor().max(0.0) as usize;
            let y1 = (p.iter().map(|q| q[1]).fold(f64::MIN, f64::max).ceil() as usize).min(res);
            for y in y0..y1 {
                for x in x0..x1 {
                    let c = [x as f64 + 0.5, y as f64 + 0.5];
                    let inside = (0..3).all(|k| {
                        let (a, b) = (p[k], p[(k + 1) % 3]);
                        sgn * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) > 0.0
                    });
                    if inside {
                        count[y * res + x] = count[y * res + x].saturating_add(1);
                    }
                }
            }
        }
        (count.iter().filter(|&&c| c > 0).count(), count.iter().filter(|&&c| c > 1).count())
    }

    fn check(mesh: &Mesh, name: &str) -> UvMesh {
        let t = Instant::now();
        let uv = unwrap(mesh);
        let dt = t.elapsed().as_secs_f32();
        let n = uv.vertices.len();
        assert_eq!(uv.uvs.len(), n);
        assert_eq!(uv.normals.len(), n);
        assert_eq!(uv.vmap.len(), n);
        for i in 0..n {
            let [u, v] = uv.uvs[i];
            assert!(u.is_finite() && v.is_finite() && (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v), "{name}: uv {u},{v}");
            assert_eq!(uv.vertices[i], mesh.vertices[uv.vmap[i] as usize], "{name}: vmap");
            let l = dot(uv.normals[i], uv.normals[i]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{name}: normal length {l}");
        }
        // Every input face appears once, with its winding, through vmap.
        let canon = |t: [u32; 3]| {
            let k = (0..3).min_by_key(|&k| t[k]).unwrap();
            [t[k], t[(k + 1) % 3], t[(k + 2) % 3]]
        };
        let mut a: Vec<[u32; 3]> = mesh.faces.iter().map(|&t| canon(t)).collect();
        let mut b: Vec<[u32; 3]> = uv.faces.iter().map(|t| canon(t.map(|i| uv.vmap[i as usize]))).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "{name}: faces");
        let flipped = uv
            .faces
            .iter()
            .filter(|t| {
                let p = t.map(|i| uv.uvs[i as usize]);
                (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]) < 0.0
            })
            .count();
        let (covered, overlap) = overlap_pixels(&uv, 1024);
        eprintln!(
            "{name}: {} faces -> {} uv vertices, {flipped} flipped uv faces, coverage {:.1}%, overlap {overlap} px, {dt:.2}s",
            mesh.faces.len(),
            n,
            100.0 * covered as f64 / (1024.0 * 1024.0)
        );
        assert!(overlap * 1000 <= covered, "{name}: {overlap} overlapping pixels of {covered}");
        uv
    }

    #[test]
    fn unwrap_sphere() {
        check(&uv_sphere(64, 128, 0.0), "sphere");
    }

    #[test]
    fn unwrap_torus() {
        check(&torus(96, 48), "torus");
    }

    #[test]
    fn unwrap_voxel_blob() {
        check(&voxel_blob(24), "voxel blob");
    }

    #[test]
    fn degenerate_faces_removed() {
        let mut m = torus(32, 16);
        let nv = m.vertices.len() as u32;
        m.vertices.push([0.0, 0.0, 0.0]);
        m.vertices.push([0.0, 0.0, 0.0]);
        m.vertices.push([1.0, 0.0, 0.0]);
        m.faces.push([0, 0, 1]);
        m.faces.push([nv, nv + 1, nv + 2]);
        let uv = unwrap(&m);
        assert_eq!(uv.faces.len(), m.faces.len() - 2);
        assert!(uv.vmap.iter().all(|&i| i < nv));
        for (i, &j) in uv.vmap.iter().enumerate() {
            assert_eq!(uv.vertices[i], m.vertices[j as usize]);
        }
    }

    #[test]
    fn chart_clustering_partitions_faces() {
        let m = voxel_blob(16);
        let c = charts::compute_charts(&m.vertices, &m.faces, &ChartParams::default());
        assert_eq!(*c.face_offset.last().unwrap(), m.faces.len());
        assert_eq!(c.chart_ids.len(), m.faces.len());
        // Ids are ordered by each chart's minimum face index.
        let mut first = vec![usize::MAX; c.count];
        for (f, &id) in c.chart_ids.iter().enumerate() {
            first[id as usize] = first[id as usize].min(f);
        }
        assert!(first.windows(2).all(|w| w[0] < w[1]));
        for i in 0..c.count {
            let (vm, fs) = c.chart(i);
            assert!(vm.windows(2).all(|w| w[0] < w[1]));
            assert!(fs.iter().flatten().all(|&j| (j as usize) < vm.len()));
        }
        eprintln!("voxel blob {} faces -> {} clusters", m.faces.len(), c.count);
    }

    #[test]
    fn unwrap_is_deterministic() {
        let m = voxel_blob(20);
        let (a, b) = (unwrap(&m), unwrap(&m));
        assert_eq!(a.faces, b.faces);
        assert_eq!(a.vmap, b.vmap);
        assert!(a.uvs.iter().zip(&b.uvs).all(|(x, y)| x[0].to_bits() == y[0].to_bits() && x[1].to_bits() == y[1].to_bits()));
    }

    /// Smooth surfaces make few, huge charts. `cargo test -p trellis-mesh --release smooth_million -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn smooth_million() {
        check(&uv_sphere(500, 1000, 0.0), "smooth sphere");
        check(&uv_sphere(500, 1000, 5e-4), "noisy sphere");
        check(&voxel_blob(160), "voxel blob");
    }
}
