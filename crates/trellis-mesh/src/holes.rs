//! CuMesh `fill_holes` (spec §2.1). OWNER: subagent A.

use rayon::prelude::*;

use crate::mesh::Mesh;

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[parent[x as usize] as usize];
        parent[x as usize] = p;
        x = p;
    }
    x
}

/// Fills boundary loops whose perimeter is below `max_perimeter` (world units)
/// with a fan around the loop's centre. Returns the number of holes filled.
pub fn fill_holes(mesh: &mut Mesh, max_perimeter: f32) -> usize {
    let nv = mesh.vertices.len();
    if mesh.faces.is_empty() {
        return 0;
    }

    // A: sorted edge keys `(min << 32) | max`, three per face.
    let mut keys = vec![0u64; mesh.faces.len() * 3];
    keys.par_chunks_mut(3).zip(mesh.faces.par_iter()).for_each(|(k, f)| {
        for j in 0..3 {
            let (a, b) = (f[j], f[(j + 1) % 3]);
            k[j] = ((a.min(b) as u64) << 32) | a.max(b) as u64;
        }
    });
    keys.par_sort_unstable();

    // B/E: boundary edges (one face) in ascending key order, vertices touching non-manifold edges.
    let mut boundaries: Vec<u64> = Vec::new();
    let mut non_manifold = vec![false; nv];
    let mut i = 0;
    while i < keys.len() {
        let k = keys[i];
        let mut j = i + 1;
        while j < keys.len() && keys[j] == k {
            j += 1;
        }
        match j - i {
            1 => boundaries.push(k),
            2 => {}
            _ => {
                non_manifold[(k >> 32) as usize] = true;
                non_manifold[(k & 0xFFFF_FFFF) as usize] = true;
            }
        }
        i = j;
    }
    drop(keys);
    let nb = boundaries.len();
    if nb == 0 {
        return 0;
    }
    let ends = |k: u64| [(k >> 32) as usize, (k & 0xFFFF_FFFF) as usize];

    // D: vertex -> boundary ordinals CSR.
    let mut offset = vec![0u32; nv + 1];
    for &k in &boundaries {
        for v in ends(k) {
            offset[v + 1] += 1;
        }
    }
    for v in 0..nv {
        offset[v + 1] += offset[v];
    }
    let mut fill = offset.clone();
    let mut vert2bound = vec![0u32; offset[nv] as usize];
    for (b, &k) in boundaries.iter().enumerate() {
        for v in ends(k) {
            vert2bound[fill[v] as usize] = b as u32;
            fill[v] += 1;
        }
    }
    drop(fill);
    let incident = |v: usize| &vert2bound[offset[v] as usize..offset[v + 1] as usize];

    // F/G: union boundary edges across manifold boundary vertices (exactly two boundary edges).
    let mut parent: Vec<u32> = (0..nb as u32).collect();
    for v in 0..nv {
        let inc = incident(v);
        if inc.len() != 2 || non_manifold[v] {
            continue;
        }
        let (ra, rb) = (find(&mut parent, inc[0]), find(&mut parent, inc[1]));
        if ra != rb {
            parent[ra.max(rb) as usize] = ra.min(rb);
        }
    }
    // Compress: ids ascending by each component's minimum ordinal (its root).
    let mut comp = vec![u32::MAX; nb];
    let mut num_comps = 0u32;
    for b in 0..nb {
        let r = find(&mut parent, b as u32) as usize;
        if r == b {
            comp[b] = num_comps;
            num_comps += 1;
        } else {
            comp[b] = comp[r];
        }
    }
    drop(parent);

    // H: a component is a loop iff every edge end has another boundary edge of the same component.
    let mut is_loop = vec![true; num_comps as usize];
    for (b, &k) in boundaries.iter().enumerate() {
        let c = comp[b];
        let closed = ends(k).iter().all(|&v| incident(v).iter().any(|&o| o as usize != b && comp[o as usize] == c));
        if !closed {
            is_loop[c as usize] = false;
        }
    }

    // Stable grouping of ordinals by component id.
    let mut comp_off = vec![0u32; num_comps as usize + 1];
    for &c in &comp {
        comp_off[c as usize + 1] += 1;
    }
    for c in 0..num_comps as usize {
        comp_off[c + 1] += comp_off[c];
    }
    let mut cfill = comp_off.clone();
    let mut grouped = vec![0u32; nb];
    for (b, &c) in comp.iter().enumerate() {
        grouped[cfill[c as usize] as usize] = b as u32;
        cfill[c as usize] += 1;
    }

    // I: fill loops below the perimeter threshold.
    let verts = &mesh.vertices;
    let mut new_vertices = Vec::new();
    let mut new_faces = Vec::new();
    for c in 0..num_comps as usize {
        if !is_loop[c] {
            continue;
        }
        let edges = &grouped[comp_off[c] as usize..comp_off[c + 1] as usize];
        let mut perimeter = 0f32;
        for &b in edges {
            let [mn, mx] = ends(boundaries[b as usize]);
            let (p0, p1) = (verts[mx], verts[mn]);
            let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            perimeter += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        }
        if !(perimeter < max_perimeter) {
            continue;
        }
        let center_id = (nv + new_vertices.len()) as u32;
        let mut sum = [0f32; 3];
        for &b in edges {
            let [mn, mx] = ends(boundaries[b as usize]);
            let (p0, p1) = (verts[mx], verts[mn]);
            for k in 0..3 {
                sum[k] += (p0[k] + p1[k]) * 0.5;
            }
            new_faces.push([mx as u32, mn as u32, center_id]);
        }
        let n = edges.len() as f32;
        new_vertices.push(sum.map(|s| s / n));
    }

    let filled = new_vertices.len();
    mesh.vertices.extend(new_vertices);
    mesh.faces.extend(new_faces);
    filled
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n x n` quad grid with spacing `h`, minus the quads in `removed`.
    fn plane(n: u32, h: f32, removed: &[(u32, u32)]) -> Mesh {
        let mut v = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                v.push([x as f32 * h, y as f32 * h, 0.0]);
            }
        }
        let id = |x: u32, y: u32| y * (n + 1) + x;
        let mut f = Vec::new();
        for y in 0..n {
            for x in 0..n {
                if removed.contains(&(x, y)) {
                    continue;
                }
                f.push([id(x, y), id(x + 1, y), id(x + 1, y + 1)]);
                f.push([id(x, y), id(x + 1, y + 1), id(x, y + 1)]);
            }
        }
        Mesh::new(v, f)
    }

    fn holes_3x3_and_1() -> Mesh {
        let mut removed = vec![(2, 2)];
        for y in 5..8 {
            for x in 5..8 {
                removed.push((x, y));
            }
        }
        plane(10, 0.01, &removed)
    }

    #[test]
    fn holes_small_only() {
        let mut m = holes_3x3_and_1();
        let (v0, f0) = (m.vertices.len(), m.faces.len());
        // Perimeters: 0.04 (small), 0.12 (3x3), 0.4 (outer border).
        assert_eq!(fill_holes(&mut m, 0.05), 1);
        assert_eq!(m.vertices.len(), v0 + 1);
        assert_eq!(m.faces.len(), f0 + 4);
        let c = m.vertices[v0];
        assert!((c[0] - 0.025).abs() < 1e-6 && (c[1] - 0.025).abs() < 1e-6 && c[2] == 0.0);
        // Fan faces are (max, min, centre) in ascending edge-key order.
        let id = |x: u32, y: u32| y * 11 + x;
        let c = v0 as u32;
        assert_eq!(&m.faces[f0..], &[[id(3, 2), id(2, 2), c], [id(2, 3), id(2, 2), c], [id(3, 3), id(3, 2), c], [id(3, 3), id(2, 3), c],]);
        assert_eq!(fill_holes(&mut m, 0.05), 0);
    }

    #[test]
    fn holes_both_but_not_border() {
        let mut m = holes_3x3_and_1();
        let (v0, f0) = (m.vertices.len(), m.faces.len());
        assert_eq!(fill_holes(&mut m, 0.2), 2);
        assert_eq!(m.vertices.len(), v0 + 2);
        assert_eq!(m.faces.len(), f0 + 4 + 12);
        // Loop order follows the minimum boundary edge key: the small hole first.
        assert!((m.vertices[v0][0] - 0.025).abs() < 1e-6);
        assert!((m.vertices[v0 + 1][0] - 0.065).abs() < 1e-6);
        // Only the outer border remains open.
        assert_eq!(fill_holes(&mut m, 0.2), 0);
        assert_eq!(fill_holes(&mut m, 1.0), 1);
        assert_eq!(fill_holes(&mut m, 1.0), 0);
    }

    #[test]
    fn holes_strict_threshold() {
        // Spacing 0.25 makes the small hole's perimeter exactly 1.0.
        let mut m = plane(10, 0.25, &[(2, 2)]);
        assert_eq!(fill_holes(&mut m, 1.0), 0);
        assert_eq!(fill_holes(&mut m, 1.0001), 1);
    }

    #[test]
    fn holes_closed_mesh() {
        let mut m = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        );
        assert_eq!(fill_holes(&mut m, 10.0), 0);
        assert_eq!(m.faces.len(), 4);
    }
}
