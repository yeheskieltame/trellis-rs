//! Mesh repair and inspection: weld, degenerate and duplicate faces, winding, loose parts.

use rayon::prelude::*;

use crate::mesh::{add, cross, dot, norm, scale, sub, Mesh};

/// For each face, the neighbour across edges `(0,1)`, `(1,2)`, `(2,0)`; `u32::MAX` on boundary and
/// non-manifold edges.
pub fn face_adjacency(faces: &[[u32; 3]]) -> Vec<[u32; 3]> {
    adjacency(faces, |_| Vec::new())
}

/// `crowded` picks the pairs among the half edges (`face * 3 + corner`) of an edge with more than
/// two faces.
fn adjacency(faces: &[[u32; 3]], crowded: impl Fn(&[(u64, u32)]) -> Vec<(u32, u32)>) -> Vec<[u32; 3]> {
    let mut keys: Vec<(u64, u32)> = faces
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, f)| (0..3).map(move |k| (edge_key(f[k], f[(k + 1) % 3]), (i * 3 + k) as u32)))
        .collect();
    keys.par_sort_unstable();
    let mut adj = vec![[u32::MAX; 3]; faces.len()];
    for run in keys.chunk_by(|a, b| a.0 == b.0) {
        let mut join = |a: u32, b: u32| {
            adj[a as usize / 3][a as usize % 3] = b / 3;
            adj[b as usize / 3][b as usize % 3] = a / 3;
        };
        match *run {
            [_] => {}
            [(_, a), (_, b)] => join(a, b),
            _ => crowded(run).into_iter().for_each(|(a, b)| join(a, b)),
        }
    }
    adj
}

/// Where several pieces of solid touch in one edge: pairs the faces that bound the same piece.
/// Empty if the faces do not bound solids (open sheets, mixed winding).
fn pair_by_solid(mesh: &Mesh, run: &[(u64, u32)]) -> Vec<(u32, u32)> {
    let (lo, hi) = ((run[0].0 >> 32) as u32, run[0].0 as u32);
    let at = |v: u32| mesh.vertices[v as usize];
    let axis = sub(at(hi), at(lo));
    let axis = scale(axis, 1.0 / norm(axis).max(1e-30));
    let arm = |h: u32| {
        let r = sub(at(mesh.faces[h as usize / 3][(h as usize % 3 + 2) % 3]), at(lo));
        sub(r, scale(axis, dot(axis, r)))
    };
    let u = arm(run[0].1);
    let v = cross(axis, u);
    // Seen along the edge, a solid starts at a face running backwards and ends at one running forwards.
    let mut around: Vec<(f32, bool, u32)> = run
        .iter()
        .map(|&(_, h)| {
            let r = arm(h);
            let starts = mesh.faces[h as usize / 3][h as usize % 3] != lo;
            (dot(r, v).atan2(dot(r, u)), starts, h)
        })
        .collect();
    if around.iter().filter(|x| x.1).count() * 2 != around.len() {
        return Vec::new();
    }
    around.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let (mut open, mut late, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
    for (_, starts, h) in around {
        match (starts, open.pop()) {
            (true, last) => open.extend(last.into_iter().chain([h])),
            (false, Some(s)) => pairs.push((s, h)),
            (false, None) => late.push(h),
        }
    }
    // The solid that contains the starting direction.
    pairs.extend(open.into_iter().rev().zip(late));
    pairs
}

pub(crate) fn edge_key(a: u32, b: u32) -> u64 {
    ((a.min(b) as u64) << 32) | a.max(b) as u64
}

pub fn drop_unused_vertices(mesh: &mut Mesh) {
    let mut map = vec![0u32; mesh.vertices.len()];
    for &v in mesh.faces.iter().flatten() {
        map[v as usize] = 1;
    }
    let mut w = 0;
    for i in 0..map.len() {
        if map[i] != 0 {
            map[i] = w;
            mesh.vertices[w as usize] = mesh.vertices[i];
            w += 1;
        }
    }
    mesh.vertices.truncate(w as usize);
    mesh.faces.par_iter_mut().for_each(|f| *f = f.map(|v| map[v as usize]));
}

/// Merges vertices closer than `eps` (0 merges only identical positions) and drops faces that
/// collapse. Returns the number of vertices removed.
pub fn weld(mesh: &mut Mesh, eps: f32) -> usize {
    let before = mesh.vertices.len();
    let mut map = vec![0u32; before];
    let mut kept: Vec<[f32; 3]> = Vec::with_capacity(before);
    if eps <= 0.0 {
        let mut seen = rustc_hash::FxHashMap::default();
        for (i, p) in mesh.vertices.iter().enumerate() {
            // `+ 0.0` turns -0.0 into 0.0 so the two compare equal.
            map[i] = *seen.entry(p.map(|x| (x + 0.0).to_bits())).or_insert_with(|| {
                kept.push(*p);
                kept.len() as u32 - 1
            });
        }
    } else {
        let mut grid: rustc_hash::FxHashMap<[i64; 3], Vec<u32>> = Default::default();
        for (i, p) in mesh.vertices.iter().enumerate() {
            let c = p.map(|x| (x as f64 / eps as f64).floor() as i64);
            let near = (0..27).find_map(|k| {
                let cell = [c[0] + k / 9 - 1, c[1] + k / 3 % 3 - 1, c[2] + k % 3 - 1];
                grid.get(&cell)?.iter().copied().find(|&j| norm(sub(kept[j as usize], *p)) <= eps)
            });
            map[i] = near.unwrap_or_else(|| {
                kept.push(*p);
                grid.entry(c).or_default().push(kept.len() as u32 - 1);
                kept.len() as u32 - 1
            });
        }
    }
    mesh.vertices = kept;
    mesh.faces.par_iter_mut().for_each(|f| *f = f.map(|v| map[v as usize]));
    mesh.faces.retain(|f| f[0] != f[1] && f[1] != f[2] && f[2] != f[0]);
    drop_unused_vertices(mesh);
    before - mesh.vertices.len()
}

fn is_degenerate(mesh: &Mesh, f: &[u32; 3]) -> bool {
    let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
    let (e0, e1, e2) = (sub(b, a), sub(c, b), sub(a, c));
    let longest = dot(e0, e0).max(dot(e1, e1)).max(dot(e2, e2));
    // Height below a millionth of the longest edge (also catches NaN).
    !(norm(cross(e0, sub(c, a))) > 1e-6 * longest)
}

/// Faces sorted by their three vertices, with whether the winding is the sorted one.
fn by_vertices(faces: &[[u32; 3]]) -> Vec<([u32; 3], bool, u32)> {
    let mut keys: Vec<_> = faces
        .par_iter()
        .enumerate()
        .map(|(i, &f)| {
            let mut s = f;
            s.sort_unstable();
            (s, f == s || f == [s[1], s[2], s[0]] || f == [s[2], s[0], s[1]], i as u32)
        })
        .collect();
    keys.par_sort_unstable();
    keys
}

/// Indices of faces that repeat an earlier face with the same winding.
fn duplicate_faces(faces: &[[u32; 3]]) -> Vec<u32> {
    by_vertices(faces).windows(2).filter(|w| w[0].0 == w[1].0 && w[0].1 == w[1].1).map(|w| w[1].2).collect()
}

/// Indices of faces lying back to back on another one: an empty fold.
pub(crate) fn folded_faces(faces: &[[u32; 3]]) -> Vec<u32> {
    let keys = by_vertices(faces);
    let mut out = Vec::new();
    for run in keys.chunk_by(|a, b| a.0 == b.0) {
        let back = run.iter().take_while(|k| !k.1).count();
        let pairs = back.min(run.len() - back);
        out.extend(run[..pairs].iter().chain(&run[run.len() - pairs..]).map(|k| k.2));
    }
    out
}

pub(crate) fn remove_folds(mesh: &mut Mesh) -> usize {
    let mut bad = vec![false; mesh.faces.len()];
    for f in folded_faces(&mesh.faces).into_iter().chain(duplicate_faces(&mesh.faces)) {
        bad[f as usize] = true;
    }
    retain_faces(mesh, |f| !bad[f])
}

/// Removes zero-area and duplicate faces. Returns how many.
pub fn remove_bad_faces(mesh: &mut Mesh) -> usize {
    let mut bad: Vec<bool> = mesh.faces.par_iter().map(|f| is_degenerate(mesh, f)).collect();
    for f in duplicate_faces(&mesh.faces) {
        bad[f as usize] = true;
    }
    retain_faces(mesh, |f| !bad[f])
}

fn retain_faces(mesh: &mut Mesh, keep: impl Fn(usize) -> bool) -> usize {
    let before = mesh.faces.len();
    let mut i = 0;
    mesh.faces.retain(|_| {
        i += 1;
        keep(i - 1)
    });
    if mesh.faces.len() != before {
        drop_unused_vertices(mesh);
    }
    before - mesh.faces.len()
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

/// Connected part of every face (sharing a vertex connects), and the number of parts.
pub fn parts(mesh: &Mesh) -> (Vec<u32>, usize) {
    let mut parent: Vec<u32> = (0..mesh.vertices.len() as u32).collect();
    for f in &mesh.faces {
        for k in 1..3 {
            let (a, b) = (find(&mut parent, f[0]), find(&mut parent, f[k]));
            parent[a.max(b) as usize] = a.min(b);
        }
    }
    let mut id = vec![u32::MAX; mesh.vertices.len()];
    let mut n = 0;
    let of_face = mesh
        .faces
        .iter()
        .map(|f| {
            let r = find(&mut parent, f[0]) as usize;
            if id[r] == u32::MAX {
                id[r] = n;
                n += 1;
            }
            id[r]
        })
        .collect();
    (of_face, n as usize)
}

fn face_area(mesh: &Mesh, f: &[u32; 3]) -> f64 {
    let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
    0.5 * norm(cross(sub(b, a), sub(c, a))) as f64
}

/// Drops the skins around inner cavities. Such a skin points into its cavity, so it encloses negative volume.
pub fn drop_cavities(mesh: &mut Mesh) {
    let (of_face, n) = parts(mesh);
    let mut volume = vec![0f64; n];
    for (f, &p) in mesh.faces.iter().zip(&of_face) {
        let [a, b, c] = f.map(|i| mesh.vertices[i as usize]);
        volume[p as usize] += dot(a, cross(b, c)) as f64;
    }
    let mut parts = of_face.iter();
    mesh.faces.retain(|_| volume[*parts.next().unwrap() as usize] > 0.0);
    drop_unused_vertices(mesh);
}

/// Keeps parts with at least `min_area` of the total surface, and of those only the `max_parts`
/// largest. The largest part always stays. Returns the number of parts removed.
pub fn remove_small_parts(mesh: &mut Mesh, min_area: f64, max_parts: usize) -> usize {
    let (of_face, n) = parts(mesh);
    let mut area = vec![0f64; n];
    for (f, &p) in mesh.faces.iter().zip(&of_face) {
        area[p as usize] += face_area(mesh, f);
    }
    let total: f64 = area.iter().sum();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| area[b].total_cmp(&area[a]));
    let mut keep = vec![false; n];
    for (rank, &p) in order.iter().enumerate() {
        keep[p] = rank == 0 || (rank < max_parts && area[p] >= min_area * total);
    }
    let removed = keep.iter().filter(|k| !**k).count();
    retain_faces(mesh, |f| keep[of_face[f] as usize]);
    removed
}

/// Gives every sheet of surface its own vertices wherever more than two faces share an edge or two
/// sheets touch in one point. Afterwards each edge has at most two faces, and a closed surface is
/// still closed. Returns vertices added.
pub fn split_non_manifold(mesh: &mut Mesh) -> usize {
    let before = mesh.vertices.len();
    let adj = adjacency(&mesh.faces, |run| pair_by_solid(mesh, run));
    let mut parent: Vec<u32> = (0..mesh.faces.len() as u32 * 3).collect();
    let corner = |f: u32, v: u32| f * 3 + mesh.faces[f as usize].iter().position(|&x| x == v).unwrap() as u32;
    for (f, n) in adj.iter().enumerate() {
        for k in 0..3 {
            if n[k] != u32::MAX && n[k] > f as u32 {
                for v in [mesh.faces[f][k], mesh.faces[f][(k + 1) % 3]] {
                    let (a, b) = (find(&mut parent, corner(f as u32, v)), find(&mut parent, corner(n[k], v)));
                    parent[a.max(b) as usize] = a.min(b);
                }
            }
        }
    }
    let mut owner = vec![u32::MAX; before];
    let mut id = vec![u32::MAX; parent.len()];
    let mut faces = mesh.faces.clone();
    for c in 0..parent.len() as u32 {
        let r = find(&mut parent, c) as usize;
        let v = mesh.faces[c as usize / 3][c as usize % 3];
        if id[r] == u32::MAX {
            id[r] = if owner[v as usize] == u32::MAX {
                owner[v as usize] = v;
                v
            } else {
                mesh.vertices.push(mesh.vertices[v as usize]);
                mesh.vertices.len() as u32 - 1
            };
        }
        faces[c as usize / 3][c as usize % 3] = id[r];
    }
    mesh.faces = faces;
    mesh.vertices.len() - before
}

/// Whether every edge is walked as often one way as the other: a surface without borders.
fn is_closed(faces: &[[u32; 3]]) -> bool {
    let mut edges: Vec<(u64, bool)> =
        faces.par_iter().flat_map_iter(|f| (0..3).map(move |k| (edge_key(f[k], f[(k + 1) % 3]), f[k] < f[(k + 1) % 3]))).collect();
    edges.par_sort_unstable();
    edges.chunk_by(|a, b| a.0 == b.0).all(|run| run.iter().filter(|e| e.1).count() * 2 == run.len())
}

/// Turns a closed surface into a watertight one: no zero-area faces, no folds, and pieces that
/// touch in an edge or point are pulled a hair (1e-4) apart. Every step keeps the surface closed.
/// Does nothing and returns false if the surface has borders.
pub fn make_watertight(mesh: &mut Mesh) -> bool {
    if mesh.faces.is_empty() || !is_closed(&mesh.faces) {
        return false;
    }
    for _ in 0..10 {
        let adj = face_adjacency(&mesh.faces);
        let thin: Vec<u32> =
            (0..mesh.faces.len() as u32).into_par_iter().filter(|&f| is_degenerate(mesh, &mesh.faces[f as usize])).collect();
        if thin.is_empty() {
            break;
        }
        let mut touched = vec![false; mesh.faces.len()];
        let mut parent: Vec<u32> = (0..mesh.vertices.len() as u32).collect();
        for f in thin {
            let t = mesh.faces[f as usize];
            let len = [0, 1, 2].map(|k| norm(sub(mesh.vertices[t[(k + 1) % 3] as usize], mesh.vertices[t[k] as usize])));
            let by = |a: &usize, b: &usize| len[*a].total_cmp(&len[*b]);
            let (short, long) = ((0..3).min_by(by).unwrap(), (0..3).max_by(by).unwrap());
            let g = adj[f as usize][long];
            if len[short] < 1e-3 * len[long] || g == u32::MAX {
                let (a, b) = (find(&mut parent, t[short]), find(&mut parent, t[(short + 1) % 3]));
                parent[a.max(b) as usize] = a.min(b);
            } else if !touched[f as usize] && !touched[g as usize] {
                // A flat triangle on its longest edge: flip that edge, which moves nothing.
                let (a, b, c) = (t[long], t[(long + 1) % 3], t[(long + 2) % 3]);
                let d = *mesh.faces[g as usize].iter().find(|&&v| v != a && v != b).unwrap();
                if d != c {
                    mesh.faces[f as usize] = [a, d, c];
                    mesh.faces[g as usize] = [d, b, c];
                }
                touched[f as usize] = true;
                touched[g as usize] = true;
            }
        }
        for f in &mut mesh.faces {
            *f = f.map(|v| find(&mut parent, v));
        }
        mesh.faces.retain(|f| f[0] != f[1] && f[1] != f[2] && f[2] != f[0]);
        let mut fold = vec![false; mesh.faces.len()];
        folded_faces(&mesh.faces).into_iter().for_each(|f| fold[f as usize] = true);
        retain_faces(mesh, |f| !fold[f]);
    }
    split_non_manifold(mesh);
    pull_apart(mesh, 1e-4);
    split_double_edges(mesh, 1e-4);
    true
}

/// Two sheets can share an edge and both of its ends (a thin handle). All but one of them get a new
/// vertex in the middle of that edge, pulled a little into the sheet.
fn split_double_edges(mesh: &mut Mesh, by: f32) {
    for _ in 0..10 {
        let extra = std::cell::RefCell::new(Vec::new());
        adjacency(&mesh.faces, |run| {
            let pairs = pair_by_solid(mesh, run);
            extra.borrow_mut().extend(pairs.iter().skip(1));
            pairs
        });
        let extra: Vec<(u32, u32)> = extra.into_inner();
        if extra.is_empty() {
            return;
        }
        let mut touched = rustc_hash::FxHashSet::default();
        for (g, h) in extra {
            let (f0, f1) = (g as usize / 3, h as usize / 3);
            if f0 == f1 || touched.contains(&f0) || touched.contains(&f1) {
                continue;
            }
            touched.extend([f0, f1]);
            let corners = |f: usize, k: usize| [0, 1, 2].map(|j| mesh.faces[f][(k + j) % 3]);
            let (s, t) = (corners(f0, g as usize % 3), corners(f1, h as usize % 3));
            let at = |v: u32| mesh.vertices[v as usize];
            let mid = scale(add(at(s[0]), at(s[1])), 0.5);
            let d = sub(scale(add(at(s[2]), at(t[2])), 0.5), mid);
            let m = mesh.vertices.len() as u32;
            mesh.vertices.push(add(mid, scale(d, (by / norm(d).max(1e-30)).min(0.1))));
            for (f, [a, b, c]) in [(f0, s), (f1, t)] {
                mesh.faces[f] = [a, m, c];
                mesh.faces.push([m, b, c]);
            }
        }
    }
}

/// Moves vertices that sit on top of each other towards their own surface.
fn pull_apart(mesh: &mut Mesh, by: f32) {
    let mut first = rustc_hash::FxHashMap::default();
    let mut shared = vec![false; mesh.vertices.len()];
    for (i, p) in mesh.vertices.iter().enumerate() {
        let j = *first.entry(p.map(|x| (x + 0.0).to_bits())).or_insert(i);
        if i != j {
            shared[i] = true;
            shared[j] = true;
        }
    }
    let mut sum = vec![[0f32; 4]; mesh.vertices.len()];
    for f in &mesh.faces {
        for k in 0..3 {
            let s = &mut sum[f[k] as usize];
            let m = add(mesh.vertices[f[(k + 1) % 3] as usize], mesh.vertices[f[(k + 2) % 3] as usize]);
            *s = [s[0] + m[0], s[1] + m[1], s[2] + m[2], s[3] + 2.0];
        }
    }
    for (i, s) in sum.iter().enumerate().filter(|(i, s)| shared[*i] && s[3] > 0.0) {
        let p = mesh.vertices[i];
        let d = sub(scale([s[0], s[1], s[2]], 1.0 / s[3]), p);
        mesh.vertices[i] = add(p, scale(d, (by / norm(d).max(1e-30)).min(0.1)));
    }
}

/// Makes neighbouring faces wind the same way and turns every part so its front faces outward.
/// Returns the number of faces flipped.
pub fn fix_winding(mesh: &mut Mesh, bvh: &crate::bvh::Bvh, offset: f32) -> usize {
    let adj = face_adjacency(&mesh.faces);
    let mut flip = vec![false; mesh.faces.len()];
    let mut group = vec![u32::MAX; mesh.faces.len()];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let same_dir = |f: u32, g: u32, k: usize| {
        let (a, b) = (mesh.faces[f as usize][k], mesh.faces[f as usize][(k + 1) % 3]);
        let t = mesh.faces[g as usize];
        (0..3).any(|j| t[j] == a && t[(j + 1) % 3] == b)
    };
    for s in 0..mesh.faces.len() {
        if group[s] != u32::MAX {
            continue;
        }
        let id = groups.len() as u32;
        group[s] = id;
        let mut list = vec![s as u32];
        let mut i = 0;
        while i < list.len() {
            let f = list[i];
            i += 1;
            for k in 0..3 {
                let g = adj[f as usize][k];
                if g != u32::MAX && group[g as usize] == u32::MAX {
                    group[g as usize] = id;
                    flip[g as usize] = flip[f as usize] ^ same_dir(f, g, k);
                    list.push(g);
                }
            }
        }
        groups.push(list);
    }
    // Sample faces of each group: which side sees more of the surroundings?
    let turn: Vec<bool> = groups
        .par_iter()
        .map(|list| {
            let step = (list.len() / 64).max(1);
            let score: i64 = list
                .iter()
                .step_by(step)
                .map(|&f| {
                    let s = crate::hidden::openness(mesh, f, bvh, offset);
                    if flip[f as usize] {
                        -s
                    } else {
                        s
                    }
                })
                .sum();
            // A tie (both sides blocked) keeps the winding most faces already had.
            score < 0 || (score == 0 && list.iter().filter(|&&f| flip[f as usize]).count() * 2 > list.len())
        })
        .collect();
    let mut n = 0;
    for f in 0..mesh.faces.len() {
        if flip[f] ^ turn[group[f] as usize] {
            mesh.faces[f].swap(1, 2);
            n += 1;
        }
    }
    n
}

/// Taubin smoothing: removes noise without the shrinking of plain Laplacian smoothing. Open
/// borders stay where they are.
pub fn smooth(mesh: &mut Mesh, iterations: usize) {
    let mut edges: Vec<(u32, u32)> =
        mesh.faces.par_iter().flat_map_iter(|f| (0..3).flat_map(move |k| [(f[k], f[(k + 1) % 3]), (f[(k + 1) % 3], f[k])])).collect();
    edges.par_sort_unstable();
    let n = mesh.vertices.len();
    let mut fixed = vec![false; n];
    let mut off = vec![0u32; n + 1];
    let mut nbr = Vec::with_capacity(edges.len() / 2);
    for run in edges.chunk_by(|a, b| a == b) {
        let (a, b) = run[0];
        nbr.push(b);
        off[a as usize + 1] += 1;
        if run.len() == 1 {
            fixed[a as usize] = true;
        }
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    for _ in 0..iterations {
        for factor in [0.5f32, -0.53] {
            let v = &mesh.vertices;
            mesh.vertices = (0..n)
                .into_par_iter()
                .with_min_len(4096)
                .map(|i| {
                    let list = &nbr[off[i] as usize..off[i + 1] as usize];
                    if fixed[i] || list.is_empty() {
                        return v[i];
                    }
                    let sum = list.iter().fold([0.0; 3], |s, &j| add(s, v[j as usize]));
                    let mean = scale(sum, 1.0 / list.len() as f32);
                    add(v[i], scale(sub(mean, v[i]), factor))
                })
                .collect();
        }
    }
}

/// Cuts the mesh at the plane `axis = at` and mirrors the half on the `positive` (or negative) side.
pub fn mirror(mesh: &mut Mesh, axis: usize, at: f32, positive: bool) {
    let side = |p: [f32; 3]| if positive { p[axis] - at } else { at - p[axis] };
    let mut cut = rustc_hash::FxHashMap::default();
    let mut faces = Vec::with_capacity(mesh.faces.len());
    let extent = {
        let (lo, hi) = mesh.bounds();
        hi[axis] - lo[axis]
    };
    let eps = extent * 1e-6;
    for p in &mut mesh.vertices {
        if (p[axis] - at).abs() <= eps {
            p[axis] = at;
        }
    }
    for f in std::mem::take(&mut mesh.faces) {
        let d = f.map(|v| side(mesh.vertices[v as usize]));
        if d.iter().all(|&x| x <= 0.0) {
            // Faces lying in the plane would double up with their mirror image.
            continue;
        }
        let mut poly: Vec<u32> = Vec::with_capacity(4);
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            let (da, db) = (d[k], d[(k + 1) % 3]);
            if da >= 0.0 {
                poly.push(a);
            }
            if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                poly.push(*cut.entry(edge_key(a, b)).or_insert_with(|| {
                    // Interpolate from the lower index so both faces get the same point.
                    let (a, b) = (mesh.vertices[a.min(b) as usize], mesh.vertices[a.max(b) as usize]);
                    let t = (at - a[axis]) / (b[axis] - a[axis]);
                    let mut p = add(a, scale(sub(b, a), t));
                    p[axis] = at;
                    mesh.vertices.push(p);
                    mesh.vertices.len() as u32 - 1
                }));
            }
        }
        for k in 1..poly.len().saturating_sub(1) {
            faces.push([poly[0], poly[k], poly[k + 1]]);
        }
    }
    let n = mesh.vertices.len() as u32;
    let image: Vec<u32> = (0..n).map(|i| if mesh.vertices[i as usize][axis] == at { i } else { i + n }).collect();
    let flipped = mesh.vertices.iter().map(|p| {
        let mut q = *p;
        q[axis] = 2.0 * at - q[axis];
        q
    });
    let flipped: Vec<_> = flipped.collect();
    mesh.vertices.extend(flipped);
    let other: Vec<[u32; 3]> = faces.iter().map(|f| [f[0], f[2], f[1]].map(|v| image[v as usize])).collect();
    faces.extend(other);
    mesh.faces = faces;
    remove_bad_faces(mesh);
    drop_unused_vertices(mesh);
}

/// What a mesh looks like to someone who has to fix it. All counts are on welded positions.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Report {
    pub vertices: usize,
    pub faces: usize,
    /// Separate pieces of surface.
    pub parts: usize,
    pub watertight: bool,
    /// Edges with a single face, and the loops they form.
    pub open_edges: usize,
    pub holes: usize,
    /// Edges shared by more than two faces.
    pub non_manifold_edges: usize,
    /// Edges whose two faces wind in opposite directions.
    pub flipped_edges: usize,
    pub degenerate_faces: usize,
    pub duplicate_faces: usize,
    pub surface_area: f64,
    /// Only for watertight meshes.
    pub volume: Option<f64>,
    /// Median edge length.
    pub edge_length: f32,
}

pub fn report(mesh: &Mesh) -> Report {
    let mut m = mesh.clone();
    weld(&mut m, 0.0);
    let mut edges: Vec<(u64, bool)> =
        m.faces.par_iter().flat_map_iter(|f| (0..3).map(move |k| (edge_key(f[k], f[(k + 1) % 3]), f[k] < f[(k + 1) % 3]))).collect();
    edges.par_sort_unstable();
    let mut r = Report { vertices: m.vertices.len(), faces: mesh.faces.len(), ..Default::default() };
    let mut open = Vec::new();
    let mut lengths = Vec::new();
    let length = |k: u64| norm(sub(m.vertices[(k >> 32) as usize], m.vertices[(k & 0xFFFF_FFFF) as usize]));
    for run in edges.chunk_by(|a, b| a.0 == b.0) {
        lengths.push(length(run[0].0));
        match run {
            [_] => open.push(run[0].0),
            [a, b] => r.flipped_edges += (a.1 == b.1) as usize,
            _ => r.non_manifold_edges += 1,
        }
    }
    if !lengths.is_empty() {
        let mid = lengths.len() / 2;
        r.edge_length = *lengths.select_nth_unstable_by(mid, f32::total_cmp).1;
    }
    r.open_edges = open.len();
    let mut parent: Vec<u32> = (0..m.vertices.len() as u32).collect();
    let mut on_border = vec![false; m.vertices.len()];
    for k in open {
        let (a, b) = ((k >> 32) as u32, k as u32);
        on_border[a as usize] = true;
        on_border[b as usize] = true;
        let (a, b) = (find(&mut parent, a), find(&mut parent, b));
        parent[a.max(b) as usize] = a.min(b);
    }
    r.holes = (0..m.vertices.len() as u32).filter(|&v| on_border[v as usize] && find(&mut parent, v) == v).count();
    r.parts = parts(&m).1;
    r.duplicate_faces = duplicate_faces(&m.faces).len();
    r.degenerate_faces = mesh.faces.par_iter().filter(|f| is_degenerate(mesh, f)).count();
    r.watertight = !m.faces.is_empty() && r.open_edges == 0 && r.non_manifold_edges == 0 && r.flipped_edges == 0;
    r.surface_area = m.faces.par_iter().map(|f| face_area(&m, f)).sum();
    r.volume = r.watertight.then(|| signed_volume(&m));
    r
}

pub fn signed_volume(m: &Mesh) -> f64 {
    m.faces
        .par_iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| m.vertices[i as usize]);
            dot(a, cross(b, c)) as f64 / 6.0
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::{tests::icosphere, Bvh};

    #[test]
    fn sphere_is_clean_and_damage_is_reported() {
        let m = icosphere(3, 0.3);
        let r = report(&m);
        assert!(r.watertight && r.parts == 1 && r.holes == 0);
        assert!((r.volume.unwrap() - 4.0 / 3.0 * std::f64::consts::PI * 0.027).abs() < 2e-3);
        let mut bad = m.clone();
        bad.faces.remove(0);
        bad.faces[40].swap(0, 1);
        let dup = bad.faces[100];
        bad.faces.push(dup);
        let r = report(&bad);
        assert!(!r.watertight);
        assert_eq!((r.holes, r.open_edges, r.flipped_edges, r.duplicate_faces, r.non_manifold_edges), (1, 3, 3, 1, 3));
    }

    #[test]
    fn repairs_split_flipped_and_dusty_sphere() {
        let clean = icosphere(3, 0.3);
        let mut m = Mesh::default();
        // Unshared vertices, every third face flipped, one tiny extra part.
        for (i, f) in clean.faces.iter().enumerate() {
            let b = m.vertices.len() as u32;
            m.vertices.extend(f.map(|v| clean.vertices[v as usize]));
            m.faces.push(if i % 3 == 0 { [b, b + 2, b + 1] } else { [b, b + 1, b + 2] });
        }
        let b = m.vertices.len() as u32;
        m.vertices.extend([[0.45, 0.45, 0.45], [0.451, 0.45, 0.45], [0.45, 0.451, 0.45]]);
        m.faces.push([b, b + 1, b + 2]);
        weld(&mut m, 1e-5);
        assert_eq!(remove_small_parts(&mut m, 1e-3, usize::MAX), 1);
        let bvh = Bvh::new(&m);
        assert_eq!(fix_winding(&mut m, &bvh, 1e-5), clean.faces.len().div_ceil(3));
        let r = report(&m);
        assert!(r.watertight && r.volume.unwrap() > 0.0, "{r:?}");
    }

    #[test]
    fn non_manifold_edges_are_split() {
        // Three triangles on one edge.
        let mut m = Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        );
        assert_eq!(split_non_manifold(&mut m), 4);
        let mut seen = std::collections::HashMap::new();
        for f in &m.faces {
            for k in 0..3 {
                *seen.entry(edge_key(f[k], f[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        assert!(seen.values().all(|&n| n <= 2));
    }

    /// Two tetrahedra sharing an edge, and a flat triangle stuck in one of the sides.
    #[test]
    fn touching_solids_become_watertight() {
        let v =
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.4], [0.3, 0.1, 0.2], [0.3, -0.1, 0.2], [-0.3, 0.1, 0.2], [-0.3, -0.1, 0.2], [0.0, 0.0, 0.2]];
        let tet = |a: u32, b: u32, c: u32, d: u32| vec![[a, b, c], [b, a, d], [c, d, a], [d, c, b]];
        let mut m = Mesh::new(v, [tet(0, 1, 2, 3), tet(0, 1, 5, 4)].concat());
        // Vertex 6 lies on the shared edge 0-1: one face gets split there, with a flat one in between.
        let k = m.faces.iter().position(|f| *f == [0, 1, 2]).unwrap();
        m.faces[k] = [0, 6, 2];
        m.faces.extend([[6, 1, 2], [0, 1, 6]]);
        assert!(is_closed(&m.faces));
        let r = report(&m);
        assert!(!r.watertight && r.non_manifold_edges == 1 && r.degenerate_faces == 1, "{r:?}");
        let volume = signed_volume(&m);
        assert!(make_watertight(&mut m));
        let r = report(&m);
        assert!(r.watertight && r.parts == 2 && r.degenerate_faces == 0, "{r:?}");
        assert!((r.volume.unwrap() / volume - 1.0).abs() < 1e-2);
        m.faces.pop();
        assert!(!make_watertight(&mut m));
    }

    /// Two tetrahedra glued by welding the whole shared edge again: the ends cannot be split apart
    /// when they are connected elsewhere, so the edge itself has to be.
    #[test]
    fn double_edges_are_split() {
        let v = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.4], [0.3, 0.1, 0.2], [0.3, -0.1, 0.2], [-0.3, 0.1, 0.2], [-0.3, -0.1, 0.2]];
        let tet = |a: u32, b: u32, c: u32, d: u32| vec![[a, b, c], [b, a, d], [c, d, a], [d, c, b]];
        let mut m = Mesh::new(v, [tet(0, 1, 2, 3), tet(0, 1, 5, 4)].concat());
        split_double_edges(&mut m, 1e-4);
        let r = report(&m);
        assert!(r.watertight && m.faces.len() == 10, "{r:?}");
    }

    #[test]
    fn smoothing_keeps_volume_and_mirror_closes() {
        let mut m = icosphere(4, 0.3);
        let v0 = signed_volume(&m);
        for (i, p) in m.vertices.iter_mut().enumerate() {
            *p = scale(*p, 1.0 + 0.01 * ((i * 7919 % 13) as f32 / 6.0 - 1.0));
        }
        let rough = |m: &Mesh| m.vertices.iter().map(|&p| (norm(p) - 0.3).abs()).sum::<f32>();
        let before = rough(&m);
        smooth(&mut m, 10);
        assert!(rough(&m) < 0.4 * before, "{} vs {before}", rough(&m));
        assert!((signed_volume(&m) / v0 - 1.0).abs() < 0.02);

        let mut m = icosphere(3, 0.3);
        for p in &mut m.vertices {
            p[0] += 0.05 + 0.2 * p[1];
        }
        mirror(&mut m, 0, 0.0, true);
        let r = report(&m);
        assert!(r.watertight, "{r:?}");
        let (lo, hi) = m.bounds();
        assert!((lo[0] + hi[0]).abs() < 1e-6 && r.volume.unwrap() > 0.0);
    }
}
