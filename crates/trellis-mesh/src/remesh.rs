//! Narrow-band dual-contouring remesh (spec §3.3).

use rayon::prelude::*;

use crate::bvh::Bvh;
use crate::clean;
use crate::mesh::{cross, dot, sub, Mesh};

/// Voxels sharing the edge parallel to each axis through a voxel's max corner.
const EDGE_NEIGHBOR_OFFSET: [[[u32; 3]; 4]; 3] = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
];

const OFFSETS8: [[u32; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];

#[inline]
fn key(c: [u32; 3], n: u64) -> u64 {
    (c[0] as u64 * n + c[1] as u64) * n + c[2] as u64
}

/// Rebuilds a consistently oriented surface at `resolution` from the unsigned
/// distance to `original` (spec §3.3 with `band`, `project_back = 0`).
pub fn remesh_dual_contour(_original: &Mesh, bvh: &Bvh, resolution: u32, band: f32) -> Mesh {
    let eps = cells(band, band, resolution);
    // Only distances below eps + limit can pass; the exact test decides.
    dual_contour(resolution, band, |p, limit, seed| bvh.near(p, (eps + limit) * 1.001 + 1e-7, seed).map(|(d, tri)| (d - eps, tri)))
}

/// Like [`remesh_dual_contour`], and closes what is narrower than `2 * gap` cells: pits, slits and cracks. It is the
/// surface a ball with a radius of `gap` cells touches when it rolls over the outside. Cavities nothing leads into become solid.
pub fn remesh_closed(bvh: &Bvh, resolution: u32, band: f32, gap: f32) -> Mesh {
    let gap = gap.max(band);
    let (eps, radius) = (cells(band, gap, resolution), cells(gap, gap, resolution));
    // Where the centre of the ball can go, without the walls of cavities: those enclose negative volume.
    let mut reach = dual_contour(resolution, gap, |p, limit, seed| {
        bvh.near(p, (radius + limit) * 1.001 + 1e-7, seed).map(|(d, tri)| (d - radius, tri))
    });
    clean::drop_cavities(&mut reach);
    let ball = Bvh::new(&reach);
    drop(reach);
    let depth = radius - eps;
    dual_contour(resolution, gap, |p, limit, seed| {
        let (d, tri) = ball.near(p, (depth + limit) * 1.001 + 1e-7, seed)?;
        // Out of the ball's reach, or in a cavity? That only shows later, so a block too large to tell stays in the search.
        let solid = bvh.near(p, radius, u32::MAX).is_some() || (limit > depth && limit.is_finite());
        Some((if solid { depth - d } else { depth + d }, tri))
    })
}

/// `n` cells as a length, on the grid that leaves room for `band`.
fn cells(n: f32, band: f32, res: u32) -> f32 {
    (n as f64 * ((res as f64 + 3.0 * band as f64) / res as f64) / res as f64) as f32
}

/// The surface where `field` is zero, negative inside. `field(point, limit, seed)` gives the value and the triangle it
/// comes from, `None` when the value is surely above `limit`; `seed` is a triangle close by.
fn dual_contour(res: u32, band: f32, field: impl Fn([f32; 3], f32, u32) -> Option<(f32, u32)> + Sync) -> Mesh {
    assert!(res > 0);
    // aabb [-0.5, 0.5]^3: center 0, extent 1.
    let scale64 = (res as f64 + 3.0 * band as f64) / res as f64;
    let scale = scale64 as f32;

    // Step 1: sparse narrow band, coarse to fine.
    let mut r = res;
    while r > 32 {
        assert!(r.is_multiple_of(2), "resolution {res} has no power-of-two base <= 32");
        r /= 2;
    }
    // Active voxels with the triangle nearest to their centre: a good first guess for the queries of
    // their children and corners.
    let keep = |c: [u32; 3], r: u32, seed: u32| -> Option<([u32; 3], u32)> {
        let thresh = (0.87 * (scale64 / r as f64)) as f32;
        let rf = r as f32;
        let p = c.map(|x| ((x as f32 + 0.5) / rf - 0.5) * scale);
        let (value, tri) = field(p, thresh, seed)?;
        (value.abs() < thresh).then_some((c, tri))
    };
    let r0 = r;
    let mut active: Vec<([u32; 3], u32)> = (0..r0 * r0 * r0)
        .into_par_iter()
        .with_min_len(64)
        .filter_map(|i| keep([i / (r0 * r0), i / r0 % r0, i % r0], r0, u32::MAX))
        .collect();
    while r < res {
        r *= 2;
        active = active
            .par_iter()
            .with_min_len(64)
            .flat_map_iter(|&(c, seed)| OFFSETS8.iter().map(move |o| ([2 * c[0] + o[0], 2 * c[1] + o[1], 2 * c[2] + o[2]], seed)))
            .filter_map(|(c, seed)| keep(c, r, seed))
            .collect();
    }
    let (coords, seeds): (Vec<[u32; 3]>, Vec<u32>) = active.into_par_iter().unzip();
    let nvox = coords.len();
    tracing::debug!("remesh: {nvox} active voxels at {res}");
    if nvox == 0 {
        return Mesh::default();
    }

    let n_vox = res as u64;
    let mut vox: Vec<(u64, u32)> = coords.par_iter().enumerate().map(|(i, &c)| (key(c, n_vox), i as u32)).collect();
    vox.par_sort_unstable_by_key(|e| e.0);
    let lookup = |c: [u32; 3]| -> Option<u32> {
        if c.iter().any(|&x| x >= res) {
            return None;
        }
        let k = key(c, n_vox);
        vox.binary_search_by_key(&k, |e| e.0).ok().map(|i| vox[i].1)
    };

    // Step 2: the field at every corner of an active voxel, one x plane after the other. The corners
    // of a plane are four shifted copies of two sorted lists, which `sort` merges.
    let plane: Vec<usize> = (0..=res as u64).into_par_iter().map(|x| vox.partition_point(|e| e.0 < x * n_vox * n_vox)).collect();
    let n_vert = res + 1;
    let rf = res as f32;
    let corners: Vec<(Vec<u32>, Vec<f32>)> = (0..n_vert as usize)
        .into_par_iter()
        .with_max_len(1)
        .map(|x| {
            let voxels = &vox[plane[x.saturating_sub(1)]..plane[(x + 1).min(res as usize)]];
            let mut at: Vec<(u32, u32)> = Vec::with_capacity(4 * voxels.len());
            for (dy, dz) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                at.extend(voxels.iter().map(|&(_, i)| {
                    let c = coords[i as usize];
                    ((c[1] + dy) * n_vert + c[2] + dz, seeds[i as usize])
                }));
            }
            at.sort_by_key(|e| e.0);
            at.dedup_by_key(|e| e.0);
            at.iter()
                .map(|&(k, seed)| {
                    let p = [x as u32, k / n_vert, k % n_vert].map(|x| (x as f32 / rf - 0.5) * scale);
                    (k, field(p, f32::INFINITY, seed).map_or(f32::INFINITY, |h| h.0))
                })
                .unzip()
        })
        .collect();

    // Step 3: dual vertex (mean of edge crossings) and the sign change on the
    // max-corner edge of each axis.
    let dual: Vec<([f32; 3], [i8; 3])> = coords
        .par_iter()
        .with_min_len(256)
        .map(|&c| {
            let mut cv = [0f32; 8];
            for i in 0..4 {
                let (keys, values) = &corners[c[0] as usize + (i & 1)];
                let at = keys.binary_search(&((c[1] + (i as u32 >> 1)) * n_vert + c[2])).unwrap();
                // The next corner along z has the next key.
                (cv[i], cv[i + 4]) = (values[at], values[at + 1]);
            }
            let val = |d: [usize; 3]| cv[d[0] + 2 * d[1] + 4 * d[2]];
            let mut sum = [0f32; 3];
            let mut count = 0i32;
            let mut dir = [0i8; 3];
            for axis in 0..3 {
                let (o1, o2) = match axis {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                for u in 0..2 {
                    for v in 0..2 {
                        let mut lo = [0; 3];
                        lo[o1] = u;
                        lo[o2] = v;
                        let mut hi = lo;
                        hi[axis] = 1;
                        let (val1, val2) = (val(lo), val(hi));
                        if (val1 < 0.0 && val2 >= 0.0) || (val1 >= 0.0 && val2 < 0.0) {
                            let t = -val1 / (val2 - val1);
                            sum[axis] += c[axis] as f32 + t;
                            sum[o1] += (c[o1] + u as u32) as f32;
                            sum[o2] += (c[o2] + v as u32) as f32;
                            count += 1;
                        }
                        if u == 1 && v == 1 {
                            dir[axis] = if val1 < 0.0 && val2 >= 0.0 {
                                1
                            } else if val1 >= 0.0 && val2 < 0.0 {
                                -1
                            } else {
                                0
                            };
                        }
                    }
                }
            }
            let p = if count > 0 { sum.map(|s| s / count as f32) } else { c.map(|x| x as f32 + 0.5) };
            (p, dir)
        })
        .collect();

    // Step 4: quads around every crossed max-corner edge (voxel-major, axis-minor).
    let quads: Vec<([u32; 4], i8)> = (0..nvox)
        .into_par_iter()
        .with_min_len(256)
        .flat_map_iter(|i| {
            let c = coords[i];
            let dir = dual[i].1;
            let lookup = &lookup;
            (0..3).filter_map(move |axis| {
                if dir[axis] == 0 {
                    return None;
                }
                let mut q = [0u32; 4];
                for (j, o) in EDGE_NEIGHBOR_OFFSET[axis].iter().enumerate() {
                    q[j] = lookup([c[0] + o[0], c[1] + o[1], c[2] + o[2]])?;
                }
                Some((q, dir[axis]))
            })
        })
        .collect();

    // Step 5: keep referenced dual vertices in ascending voxel order.
    let mut used = vec![false; nvox];
    for (q, _) in &quads {
        for &v in q {
            used[v as usize] = true;
        }
    }
    let mut remap = vec![u32::MAX; nvox];
    let mut vertices = Vec::new();
    for i in 0..nvox {
        if used[i] {
            remap[i] = vertices.len() as u32;
            vertices.push(dual[i].0.map(|x| (x / rf - 0.5) * scale));
        }
    }

    // Step 6: triangulation with the original's split quirk (spec §3.3 step 6).
    let pos = &vertices;
    let align = |t: &[u32; 6]| -> f32 {
        let p = |k: usize| pos[t[k] as usize];
        let n0 = cross(sub(p(1), p(0)), sub(p(2), p(0)));
        let n1 = cross(sub(p(2), p(1)), sub(p(3), p(1)));
        dot(n0, n1).abs()
    };
    let faces: Vec<[u32; 3]> = quads
        .par_iter()
        .with_min_len(256)
        .flat_map_iter(|&(q, dir)| {
            let q = q.map(|v| remap[v as usize]);
            let (t1, t2) = if dir == 1 {
                ([q[0], q[2], q[1], q[0], q[3], q[2]], [q[0], q[3], q[1], q[3], q[2], q[1]])
            } else {
                ([q[0], q[1], q[2], q[0], q[2], q[3]], [q[0], q[1], q[3], q[3], q[1], q[2]])
            };
            let t = if align(&t1) > align(&t2) { t1 } else { t2 };
            [[t[0], t[1], t[2]], [t[3], t[4], t[5]]]
        })
        .collect();

    Mesh::new(vertices, faces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::tests::icosphere;
    use std::collections::HashMap;
    use std::time::Instant;

    fn signed_volume(m: &Mesh) -> f64 {
        m.faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|i| m.vertices[i as usize].map(|x| x as f64));
                (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
            })
            .sum()
    }

    /// Every directed edge appears once and its reverse once.
    fn check_closed_oriented(m: &Mesh) {
        let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
        for f in &m.faces {
            assert!(f[0] != f[1] && f[1] != f[2] && f[2] != f[0], "degenerate face {f:?}");
            for k in 0..3 {
                *edges.entry((f[k], f[(k + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &n) in &edges {
            assert_eq!(n, 1, "directed edge ({a},{b}) used {n} times");
            assert_eq!(edges.get(&(b, a)), Some(&1), "edge ({a},{b}) has no opposite");
        }
    }

    fn components(m: &Mesh) -> usize {
        let mut parent: Vec<u32> = (0..m.vertices.len() as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        }
        for f in &m.faces {
            for k in 1..3 {
                let (a, b) = (find(&mut parent, f[0]), find(&mut parent, f[k]));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
        (0..m.vertices.len() as u32).filter(|&v| find(&mut parent, v) == v).count()
    }

    #[test]
    fn remesh_sphere_closed_oriented() {
        let sphere = icosphere(5, 0.3);
        let bvh = Bvh::new(&sphere);
        let res = 64;
        let out = remesh_dual_contour(&sphere, &bvh, res, 1.0);
        assert!(!out.faces.is_empty());
        check_closed_oriented(&out);
        // Outer shell faces out, inner shell faces the centre: net volume is the band.
        let vol = signed_volume(&out);
        assert!(vol > 0.0, "signed volume {vol}");
        assert_eq!(components(&out), 2);

        let scale = (res as f32 + 3.0) / res as f32;
        let eps = scale / res as f32;
        let cell = scale / res as f32;
        let mut worst = 0f32;
        for &v in &out.vertices {
            worst = worst.max((bvh.closest(v).dist - eps).abs());
        }
        assert!(worst < 0.25 * cell, "max |UDF - eps| = {worst}, cell {cell}");
        // Every face normal points away from the original surface's band.
        for f in &out.faces {
            let [a, b, c] = f.map(|i| out.vertices[i as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let ctr = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            let r = dot(ctr, ctr).sqrt();
            let outward = dot(n, ctr) > 0.0;
            assert_eq!(outward, r > 0.3, "face at radius {r}");
        }
    }

    #[test]
    fn remesh_open_sheet_becomes_shell() {
        // A single quad sheet: DC thickens it into one closed, outward shell.
        let m = Mesh::new(vec![[-0.2, -0.2, 0.01], [0.2, -0.2, 0.01], [0.2, 0.2, 0.01], [-0.2, 0.2, 0.01]], vec![[0, 1, 2], [0, 2, 3]]);
        let bvh = Bvh::new(&m);
        let out = remesh_dual_contour(&m, &bvh, 64, 1.0);
        check_closed_oriented(&out);
        assert_eq!(components(&out), 1);
        assert!(signed_volume(&out) > 0.0);
    }

    #[test]
    fn closes_narrow_gaps_only() {
        // Three boxes in a row: a slit of 2 cells between the first two, 12 cells to the third.
        let (res, cell) = (128, 1.0 / 128.0);
        let mut m = Mesh::default();
        for x0 in [-20.0, 2.0, 34.0] {
            let n = m.vertices.len() as u32;
            m.vertices
                .extend((0..8).map(|i| [x0 + 20.0 * (i & 1) as f32, 20.0 * (i >> 1 & 1) as f32, 20.0 * (i >> 2) as f32].map(|v| v * cell)));
            let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
            m.faces.extend(quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).map(|f| f.map(|i| i + n)));
        }
        let bvh = Bvh::new(&m);
        assert_eq!(
            components(&remesh_dual_contour(&m, &bvh, res, 1.0)),
            5,
            "an outer skin for the joined pair or each box, and the cavities"
        );
        let out = remesh_closed(&bvh, res, 1.0, 3.0);
        check_closed_oriented(&out);
        assert_eq!(components(&out), 2, "two boxes became one, the third stays apart, no cavities");
        // Flat sides stay where the plain remesh puts them.
        let top = out.vertices.iter().map(|v| v[2]).fold(f32::MIN, f32::max);
        assert!((top - 21.0 * cell).abs() < 0.3 * cell, "top at {} cells", top / cell);
    }

    #[test]
    fn closing_a_ball_leaves_no_hole() {
        // The search starts at blocks of 8 cells. Some have their middle in the cavity and the surface in a corner.
        let sphere = icosphere(5, 0.3);
        let out = remesh_closed(&Bvh::new(&sphere), 256, 1.0, 3.0);
        check_closed_oriented(&out);
        assert_eq!(components(&out), 1, "the outside only");
    }

    #[test]
    fn remesh_is_deterministic() {
        let sphere = icosphere(3, 0.25);
        let bvh = Bvh::new(&sphere);
        let a = remesh_dual_contour(&sphere, &bvh, 48, 1.0);
        let b = remesh_dual_contour(&sphere, &bvh, 48, 1.0);
        assert_eq!(a.faces, b.faces);
        assert_eq!(a.vertices, b.vertices);
    }

    #[test]
    #[ignore]
    fn remesh_bench() {
        let sphere = icosphere(7, 0.4);
        let t0 = Instant::now();
        let bvh = Bvh::new(&sphere);
        let tb = t0.elapsed();
        let t1 = Instant::now();
        let out = remesh_dual_contour(&sphere, &bvh, 512, 1.0);
        let tr = t1.elapsed();
        eprintln!(
            "remesh R=512: input {} tris (BVH {:.3}s) -> {} verts, {} faces in {:.3}s",
            sphere.faces.len(),
            tb.as_secs_f32(),
            out.vertices.len(),
            out.faces.len(),
            tr.as_secs_f32()
        );
        assert!(signed_volume(&out) > 0.0);
    }

    #[test]
    #[ignore]
    fn remesh_real_data() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/data");
        for name in ["blob.trlvox", "blob_big.trlvox"] {
            let raw = crate::VoxelOutput::load(&dir.join(name)).unwrap();
            let mesh = crate::decoded_mesh(&raw);
            let t0 = Instant::now();
            let bvh = Bvh::new(&mesh);
            let tb = t0.elapsed();
            let t1 = Instant::now();
            let worst =
                mesh.faces.par_iter().flat_map_iter(|f| f.map(|i| bvh.closest(mesh.vertices[i as usize]).dist)).reduce(|| 0.0, f32::max);
            let tq = t1.elapsed();
            assert!(worst <= 1e-6, "{name}: vertex queries back at {worst}");
            let t2 = Instant::now();
            let out = remesh_dual_contour(&mesh, &bvh, raw.resolution as u32, 1.0);
            let tr = t2.elapsed();
            let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
            for f in &out.faces {
                for k in 0..3 {
                    *edges.entry((f[k], f[(k + 1) % 3])).or_default() += 1;
                }
            }
            let multi = edges.values().filter(|&&n| n > 1).count();
            let open = edges.keys().filter(|&&(a, b)| !edges.contains_key(&(b, a))).count();
            let bad = format!("{multi} repeated, {open} unpaired");
            eprintln!(
                "{name}: R={} input {} faces; BVH {:.3}s, {} vertex queries {:.3}s; remesh {:.3}s -> {} verts, {} faces, \
                 {} components, signed volume {:.5}, directed edges: {bad}",
                raw.resolution,
                mesh.faces.len(),
                tb.as_secs_f32(),
                mesh.faces.len() * 3,
                tq.as_secs_f32(),
                tr.as_secs_f32(),
                out.vertices.len(),
                out.faces.len(),
                components(&out),
                signed_volume(&out),
            );
        }
    }
}
