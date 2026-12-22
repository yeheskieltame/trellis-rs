//! Finds faces that can never be seen from outside the object. The decoder and the narrow-band
//! remesh both produce a second, inner skin; its polygons and texels are pure waste in an opaque
//! asset.

use rayon::prelude::*;

use crate::bvh::Bvh;
use crate::mesh::{add, cross, dot, norm, scale, sub, Mesh};

/// Directions tried per face. A face is hidden only if all of those on its front side are blocked.
const RAYS: usize = 128;
/// Patches smaller than this take the label of their surroundings.
const MIN_PATCH: usize = 48;

/// Evenly spread unit directions, ordered so that any prefix is spread out too.
fn directions(n: usize) -> Vec<[f32; 3]> {
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let bits = n.next_power_of_two().trailing_zeros();
    (0..n.next_power_of_two())
        .map(|i| (i as u32).reverse_bits() >> (32 - bits))
        .filter(|&i| (i as usize) < n)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f32 + 1.0) / n as f32;
            let r = (1.0 - z * z).sqrt();
            let a = golden * i as f32;
            [r * a.cos(), r * a.sin(), z]
        })
        .collect()
}

/// Faces in the same cell of this size (world units) that point the same way share one answer.
const CELL: f32 = 1.0 / 256.0;

/// Per face of `mesh`: can it be reached from far away, with `occluder` in the way? `offset` lifts
/// the ray origins off the surface (world units). With `two_sided` the back counts too, for meshes
/// whose winding cannot be trusted. The mesh is expected in the unit cube.
pub fn visible_faces(mesh: &Mesh, occluder: &Bvh, offset: f32, two_sided: bool) -> Vec<bool> {
    let dirs = directions(RAYS);
    let geom = |f: &[u32; 3]| {
        let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
        (scale(add(add(a, b), c), 1.0 / 3.0), cross(sub(b, a), sub(c, a)))
    };
    let test = |f: u32| {
        let (p, n) = geom(&mesh.faces[f as usize]);
        let len = norm(n);
        if !(len > 0.0) {
            return true;
        }
        let n = scale(n, 1.0 / len);
        dirs.iter().any(|&d| {
            let side = dot(n, d);
            (side > 0.02 || (two_sided && side < -0.02))
                && !occluder.occluded(add(p, scale(n, offset.copysign(side))), d, 0.0, f32::INFINITY)
        })
    };
    // Group key: cell plus normal octant, so the two skins of a thin wall never share a group.
    let mut order: Vec<(u64, u32)> = mesh
        .faces
        .par_iter()
        .enumerate()
        .map(|(i, f)| {
            let (p, n) = geom(f);
            let c = p.map(|x| (((x + 1.0) / CELL) as u64).min(0xF_FFFF));
            let octant = n.iter().enumerate().fold(0, |o, (k, &x)| o | ((x < 0.0) as u64) << k);
            (c[0] << 43 | c[1] << 23 | c[2] << 3 | octant, i as u32)
        })
        .collect();
    order.par_sort_unstable();
    let groups: Vec<&[(u64, u32)]> = order.chunk_by(|a, b| a.0 == b.0).collect();
    let seen: Vec<bool> = groups
        .par_iter()
        .with_min_len(64)
        .map(|g| {
            // Majority of three samples: one ray through a pinhole must not save a hidden patch.
            let mid = test(g[g.len() / 2].1);
            if g.len() < 3 {
                return mid;
            }
            let first = test(g[0].1);
            if first == mid {
                mid
            } else {
                test(g[g.len() - 1].1)
            }
        })
        .collect();
    let mut out = vec![true; mesh.faces.len()];
    for (g, &v) in groups.iter().zip(&seen) {
        for &(_, f) in *g {
            out[f as usize] = v;
        }
    }
    out
}

/// How much more open the front of face `f` is than its back: unblocked rays in front minus behind.
pub(crate) fn openness(mesh: &Mesh, f: u32, bvh: &Bvh, offset: f32) -> i64 {
    thread_local!(static DIRS: Vec<[f32; 3]> = directions(64));
    let [a, b, c] = mesh.faces[f as usize].map(|i| mesh.vertices[i as usize]);
    let n = cross(sub(b, a), sub(c, a));
    let n = scale(n, 1.0 / norm(n).max(1e-30));
    let p = scale(add(add(a, b), c), 1.0 / 3.0);
    DIRS.with(|dirs| {
        dirs.iter()
            .map(|&d| {
                let side = dot(n, d);
                let open = !bvh.occluded(add(p, scale(n, offset.copysign(side))), d, 0.0, f32::INFINITY);
                if !open {
                    0
                } else if side > 0.0 {
                    1
                } else {
                    -1
                }
            })
            .sum()
    })
}

/// Connected patches of equally labelled faces (across shared edges): patch id per face and sizes.
fn patches(adj: &[[u32; 3]], label: &[bool]) -> (Vec<u32>, Vec<usize>) {
    let mut id = vec![u32::MAX; label.len()];
    let mut sizes = Vec::new();
    let mut stack = Vec::new();
    for s in 0..label.len() {
        if id[s] != u32::MAX {
            continue;
        }
        let p = sizes.len() as u32;
        id[s] = p;
        stack.push(s as u32);
        let mut n = 0;
        while let Some(f) = stack.pop() {
            n += 1;
            for &g in &adj[f as usize] {
                if g != u32::MAX && id[g as usize] == u32::MAX && label[g as usize] == label[s] {
                    id[g as usize] = p;
                    stack.push(g);
                }
            }
        }
        sizes.push(n);
    }
    (id, sizes)
}

/// Removes hidden faces; returns how many. Small hidden patches inside a visible area (deep creases)
/// are kept, and small visible specks on a hidden skin (light leaking through a pinhole) are removed.
pub fn remove_hidden(mesh: &mut Mesh, occluder: &Bvh, offset: f32, two_sided: bool) -> usize {
    let mut visible = visible_faces(mesh, occluder, offset, two_sided);
    let adj = crate::clean::face_adjacency(&mesh.faces);
    for flip_to in [true, false] {
        let (id, sizes) = patches(&adj, &visible);
        // Only patches that touch the other label can be absorbed; whole small shells stay as they are.
        let mut touches = vec![false; sizes.len()];
        for (f, n) in adj.iter().enumerate() {
            if n.iter().any(|&g| g != u32::MAX && visible[g as usize] != visible[f]) {
                touches[id[f] as usize] = true;
            }
        }
        for f in 0..visible.len() {
            let p = id[f] as usize;
            if visible[f] != flip_to && sizes[p] < MIN_PATCH && touches[p] {
                visible[f] = flip_to;
            }
        }
    }
    let before = mesh.faces.len();
    let mut keep = visible.iter();
    mesh.faces.retain(|_| *keep.next().unwrap());
    crate::clean::drop_unused_vertices(mesh);
    before - mesh.faces.len()
}
