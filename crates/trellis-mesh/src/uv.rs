//! UV unwrap: degenerate removal, CuMesh chart clustering, xatlas per chart,
//! vertex normals (spec §3.5, §3.6).

mod charts;
mod xatlas;

use std::time::Instant;

use crate::mesh::{cross, dot, sub, Mesh, UvMesh};
use rayon::prelude::*;

pub use charts::ChartParams;
pub use xatlas::{ChartOptions, PackOptions};

/// xatlas `PackOptions::padding`. The original keeps 0: with `bilinear = true` and the atlas scaled
/// to ~1024², charts are already separated by ~1 atlas texel (~4 texels of the 4096 texture), and the
/// bake inpaints the gutters. Raise to 1-2 only if mipmapped sampling shows seam bleeding.
pub const PACK_PADDING: u32 = 0;

/// `ChartParams::max_chart_faces` used by [`unwrap`]. 0 keeps CuMesh's unbounded clusters. xatlas
/// chart growth is quadratic in chart size, so large smooth clusters dominate the run time.
pub const MAX_CHART_FACES: u32 = 0;

pub fn pack_options() -> PackOptions {
    PackOptions { padding: PACK_PADDING, ..PackOptions::default() }
}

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
/// NaN falls back to the (unnormalised) cross of the first incident face.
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
                crosses[f0 as usize]
            } else {
                n
            }
        })
        .collect()
}

pub fn unwrap(mesh: &Mesh) -> UvMesh {
    let params = ChartParams { max_chart_faces: MAX_CHART_FACES, ..ChartParams::default() };
    unwrap_with(mesh, &params, &ChartOptions::default(), &pack_options()).expect("uv unwrap failed")
}

/// As [`unwrap`], with charts kept about two texels apart in a texture of `size` pixels. The plain
/// packing only separates charts by one texel of a ~1K atlas, so below 4K their colours would mix.
pub fn unwrap_for(mesh: &Mesh, size: u32) -> UvMesh {
    if size >= 4096 {
        return unwrap(mesh);
    }
    // xatlas overshoots the requested resolution by about a third.
    let pack = PackOptions { padding: 2, resolution: size * 3 / 4, ..PackOptions::default() };
    unwrap_with(mesh, &ChartParams::default(), &ChartOptions::default(), &pack).expect("uv unwrap failed")
}

pub fn unwrap_with(mesh: &Mesh, chart_params: &ChartParams, chart_options: &ChartOptions, pack: &PackOptions) -> anyhow::Result<UvMesh> {
    let t0 = Instant::now();
    let (s, to_input) = remove_degenerate(mesh);
    if s.faces.is_empty() {
        return Ok(UvMesh::default());
    }
    let charts = charts::compute_charts(&s.vertices, &s.faces, chart_params);
    let t1 = Instant::now();
    tracing::info!(
        "uv: {} faces ({} degenerate removed), {} clusters in {:.2}s",
        s.faces.len(),
        mesh.faces.len() - s.faces.len(),
        charts.count,
        (t1 - t0).as_secs_f32()
    );

    let mut atlas = xatlas::Atlas::new();
    let mut positions = Vec::new();
    for i in 0..charts.count {
        let (vm, fs) = charts.chart(i);
        positions.clear();
        positions.extend(vm.iter().map(|&j| s.vertices[j as usize]));
        atlas.add_mesh(&positions, fs)?;
    }
    atlas.compute_charts(chart_options);
    let t2 = Instant::now();
    atlas.pack_charts(pack);
    let t3 = Instant::now();
    let info = atlas.info();
    anyhow::ensure!(info.mesh_count as usize == charts.count, "xatlas returned {} meshes", info.mesh_count);
    tracing::info!(
        "uv: xatlas {} charts, atlas {}x{}, compute {:.2}s, pack {:.2}s",
        info.chart_count,
        info.width,
        info.height,
        (t2 - t1).as_secs_f32(),
        (t3 - t2).as_secs_f32()
    );

    let (w, h) = (info.width as f32, info.height as f32);
    let mut vmap = Vec::new();
    let mut faces = Vec::with_capacity(s.faces.len());
    let mut uvs = Vec::new();
    let mut largest = 0;
    for i in 0..charts.count {
        let out = atlas.mesh(i as u32);
        largest = out.chart_faces.iter().copied().max().unwrap_or(0).max(largest);
        let (vm, _) = charts.chart(i);
        let base = vmap.len() as u32;
        vmap.extend(out.xref.iter().map(|&x| vm[x as usize]));
        faces.extend(out.faces.iter().map(|t| t.map(|j| j + base)));
        if w > 0.0 && h > 0.0 {
            uvs.extend(out.uv.iter().map(|uv| [uv[0] / w, uv[1] / h]));
        } else {
            uvs.extend(out.uv.iter().map(|_| [0.0, 0.0]));
        }
    }
    drop(atlas);

    let normals_s = vertex_normals(&s);
    let vertices = vmap.par_iter().map(|&j| s.vertices[j as usize]).collect();
    let normals = vmap.par_iter().map(|&j| normals_s[j as usize]).collect();
    let vmap = vmap.into_iter().map(|j| to_input[j as usize]).collect();
    tracing::info!(
        "uv: {} vertices, {} faces, largest xatlas chart {largest} faces, gather {:.2}s, total {:.2}s",
        uvs.len(),
        faces.len(),
        t3.elapsed().as_secs_f32(),
        t0.elapsed().as_secs_f32()
    );
    Ok(UvMesh { vertices, faces, uvs, normals, vmap })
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

    /// ~1M faces: `cargo test -p trellis-mesh --release uv::tests::large -- --ignored --nocapture`.
    /// `UV_VOXEL=<grid>` uses a voxel blob instead; `UV_NOISE` sets the per-vertex radial noise (default 5e-4 on a smooth bumpy sphere: worst case
    /// for xatlas), `UV_CAP` sets `ChartParams::max_chart_faces`.
    #[test]
    #[ignore]
    fn large() {
        let noise = std::env::var("UV_NOISE").map(|v| v.parse().unwrap()).unwrap_or(5e-4);
        let cap = std::env::var("UV_CAP").map(|v| v.parse().unwrap()).unwrap_or(MAX_CHART_FACES);
        let m = match std::env::var("UV_VOXEL") {
            Ok(g) => voxel_blob(g.parse().unwrap()),
            Err(_) => uv_sphere(500, 1000, noise),
        };
        let params = ChartParams { max_chart_faces: cap, ..ChartParams::default() };
        let t = Instant::now();
        let c = charts::compute_charts(&m.vertices, &m.faces, &params);
        let mut sizes: Vec<usize> = (0..c.count).map(|i| c.face_offset[i + 1] - c.face_offset[i]).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        eprintln!("clustering: {} clusters in {:.2}s, largest {:?}", c.count, t.elapsed().as_secs_f32(), &sizes[..sizes.len().min(5)]);
        let t = Instant::now();
        let uv = unwrap_with(&m, &params, &ChartOptions::default(), &pack_options()).unwrap();
        let dt = t.elapsed().as_secs_f32();
        let (covered, overlap) = overlap_pixels(&uv, 1024);
        eprintln!(
            "noise {noise} cap {cap}: {} faces -> {} uv vertices in {dt:.2}s, coverage {:.1}%, overlap {overlap} px",
            uv.faces.len(),
            uv.vertices.len(),
            100.0 * covered as f64 / (1024.0 * 1024.0)
        );
        assert!(overlap * 1000 <= covered);
    }
}
