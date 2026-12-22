//! CuMesh parallel QEM simplification (spec §3.4, `CuMesh/src/simplify.cu`).
//!
//! Every step rebuilds adjacency from scratch, prices each edge collapse, and collapses an
//! independent set of edges (a few with `optimal`) whose packed `(cost, edge id)` key is the minimum over all faces
//! around both endpoints. The result does not depend on thread scheduling.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};

use rayon::prelude::*;

use crate::mesh::{add, cross, dot, scale, sub, Mesh};

const THRESH: f64 = 1e-8;
const LAMBDA_EDGE_LENGTH: f32 = 1e-2;
const LAMBDA_SKINNY: f32 = 1e-3;
const MAX_STEPS: usize = 200;
/// Independent sets chosen per pricing of the edges (`optimal`; the original chooses one).
const MAX_ROUNDS: usize = 3;
/// With `optimal`, each step collapses among this share of the cheapest edges, instead of raising a
/// fixed threshold until enough of them qualify.
const CHEAPEST: f64 = 0.1;

/// Simplifies until the face count is at most `target_faces` (the last step stops there instead of
/// overshooting by several percent as the original does).
pub fn simplify(mesh: &mut Mesh, target_faces: usize) {
    simplify_with(mesh, target_faces, false);
}

/// As [`simplify`]; `optimal` places merged vertices where the quadric error is lowest instead of at
/// the edge midpoint (a quarter to a third less geometric error, see `examples/simplify_error.rs`),
/// and removes the empty folds that collapsing leaves behind.
///
/// Topology is not preserved on purpose: decoder output is riddled with tiny tunnels, and refusing
/// or penalising collapses that close them blocks low targets and raises the error.
pub fn simplify_with(mesh: &mut Mesh, target_faces: usize, optimal: bool) {
    if mesh.faces.len() <= target_faces {
        return;
    }
    // Back-to-back faces that were there before (a two-sided leaf) are meant to stay.
    let clean_folds = optimal && crate::clean::folded_faces(&mesh.faces).is_empty();
    reduce(mesh, target_faces, optimal);
    if clean_folds {
        crate::clean::remove_folds(mesh);
    }
}

fn reduce(mesh: &mut Mesh, target_faces: usize, optimal: bool) {
    let mut num_faces = mesh.faces.len();
    let mut ws = Workspace { optimal, ..Default::default() };
    let mut thresh = THRESH;
    for step in 0..MAX_STEPS {
        ws.max_remove = num_faces - target_faces;
        simplify_step(mesh, &mut ws, LAMBDA_EDGE_LENGTH, LAMBDA_SKINNY, thresh as f32);
        let new_faces = mesh.faces.len();
        tracing::debug!("simplify step {step}: {} faces, thresh {thresh:.1e}", new_faces);
        if new_faces <= target_faces {
            return;
        }
        if ((num_faces - new_faces) as f64) / (num_faces as f64) < 1e-2 {
            thresh *= 10.0;
        }
        num_faces = new_faces;
    }
    tracing::warn!("simplify: stopped after {MAX_STEPS} steps at {num_faces} faces (target {target_faces})");
}

/// Buffers reused across steps.
#[derive(Default)]
struct Workspace {
    /// Place merged vertices at the quadric minimum.
    optimal: bool,
    /// Stop a step after about this many removed faces; 0 means no limit.
    max_remove: usize,
    /// Vertex -> face CSR, each list in ascending face id.
    v2f_off: Vec<u32>,
    v2f_cur: Vec<u32>,
    v2f: Vec<u32>,
    boundary: Vec<u8>,
    /// Edges `(min, max)`, sorted.
    edges: Vec<[u32; 2]>,
    planes: Vec<[f32; 4]>,
    qems: Vec<Qem>,
    costs: Vec<f32>,
    vert_min: Vec<u64>,
    /// Edges still up for collapse in this step, and the list for the next round.
    live: Vec<u32>,
    next: Vec<u32>,
    collapses: Vec<u32>,
    vert_kept: Vec<u8>,
    face_kept: Vec<u8>,
    vert_map: Vec<u32>,
}

/// Raw pointer for disjoint parallel writes.
#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

fn atomic_u32(v: &mut [u32]) -> &[AtomicU32] {
    // SAFETY: AtomicU32 has the same layout as u32 and we hold the unique borrow.
    unsafe { &*(v as *mut [u32] as *const [AtomicU32]) }
}

fn atomic_u64(v: &mut [u64]) -> &[AtomicU64] {
    // SAFETY: AtomicU64 has the same layout as u64 and we hold the unique borrow.
    unsafe { &*(v as *mut [u64] as *const [AtomicU64]) }
}

/// Exclusive scan in place; `v` must end with a 0 slot that receives the total.
fn exclusive_scan(v: &mut [u32]) -> usize {
    let mut s = 0u32;
    for x in v.iter_mut() {
        let c = *x;
        *x = s;
        s += c;
    }
    s as usize
}

/// Symmetric 4x4 quadric, upper triangle `[00,01,02,03,11,12,13,22,23,33]`.
#[derive(Clone, Copy, Default)]
struct Qem([f32; 10]);

impl Qem {
    fn add_plane(&mut self, p: [f32; 4]) {
        let [a, b, c, d] = p;
        let e = &mut self.0;
        e[0] += a * a;
        e[1] += a * b;
        e[2] += a * c;
        e[3] += a * d;
        e[4] += b * b;
        e[5] += b * c;
        e[6] += b * d;
        e[7] += c * c;
        e[8] += c * d;
        e[9] += d * d;
    }

    fn plus(&self, o: &Qem) -> Qem {
        Qem(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }

    /// `x^T Q x` with `x = (p, 1)`, summed in the order of `dtypes.cuh`.
    fn evaluate(&self, p: [f32; 3]) -> f32 {
        let e = &self.0;
        let [x, y, z] = p;
        let w = 1.0f32;
        let mut r = 0.0f32;
        r += e[0] * x * x;
        r += 2.0 * e[1] * x * y;
        r += 2.0 * e[2] * x * z;
        r += 2.0 * e[3] * x * w;
        r += e[4] * y * y;
        r += 2.0 * e[5] * y * z;
        r += 2.0 * e[6] * y * w;
        r += e[7] * z * z;
        r += 2.0 * e[8] * z * w;
        r += e[9] * w * w;
        r
    }
}

fn norm2(a: [f32; 3]) -> f32 {
    dot(a, a)
}

/// The point near edge `p0 p1` with the lowest quadric error, if it is well defined. `q` is pulled
/// slightly towards the midpoint so flat regions stay stable.
fn optimal_position(q: &Qem, p0: [f32; 3], p1: [f32; 3]) -> Option<[f32; 3]> {
    let mid = scale(add(p0, p1), 0.5);
    let e = q.0.map(|x| x as f64);
    let m = mid.map(|x| x as f64);
    let w = 1e-3 * (e[0] + e[4] + e[7]);
    let (a, b, c, d, f, i) = (e[0] + w, e[1], e[2], e[4] + w, e[5], e[7] + w);
    // Solve A x = -(gradient at mid), x relative to the midpoint.
    let g = [
        -(e[0] * m[0] + e[1] * m[1] + e[2] * m[2] + e[3]),
        -(e[1] * m[0] + e[4] * m[1] + e[5] * m[2] + e[6]),
        -(e[2] * m[0] + e[5] * m[1] + e[7] * m[2] + e[8]),
    ];
    let (c0, c1, c2) = (d * i - f * f, c * f - b * i, b * f - c * d);
    let det = a * c0 + b * c1 + c * c2;
    if !(det > 0.0) {
        return None;
    }
    let x = [
        (c0 * g[0] + c1 * g[1] + c2 * g[2]) / det,
        (c1 * g[0] + (a * i - c * c) * g[1] + (b * c - a * f) * g[2]) / det,
        (c2 * g[0] + (b * c - a * f) * g[1] + (a * d - b * b) * g[2]) / det,
    ];
    let x = x.map(|v| v as f32);
    (norm2(x) <= norm2(sub(p1, p0))).then(|| add(mid, x))
}

/// The collapse target: the midpoint, or the boundary endpoint if exactly one is on the boundary.
fn collapse_position(p0: [f32; 3], p1: [f32; 3], b0: bool, b1: bool) -> [f32; 3] {
    let w0: f32 = match (b0, b1) {
        (true, false) => 1.0,
        (false, true) => 0.0,
        _ => 0.5,
    };
    add(scale(p0, w0), scale(p1, 1.0 - w0))
}

fn target_position(optimal: bool, qems: &[Qem], boundary: &[u8], e0: u32, e1: u32, p0: [f32; 3], p1: [f32; 3]) -> [f32; 3] {
    let (b0, b1) = (boundary[e0 as usize] != 0, boundary[e1 as usize] != 0);
    if optimal && !b0 && !b1 {
        if let Some(p) = optimal_position(&qems[e0 as usize].plus(&qems[e1 as usize]), p0, p1) {
            return p;
        }
    }
    collapse_position(p0, p1, b0, b1)
}

fn simplify_step(mesh: &mut Mesh, ws: &mut Workspace, lambda_len: f32, lambda_skinny: f32, thresh: f32) {
    let nv = mesh.vertices.len();
    let nf = mesh.faces.len();
    build_vert2face(&mesh.faces, nv, ws);
    build_edges(&mesh.faces, nv, ws);
    compute_qems(mesh, ws);
    let thresh = if ws.optimal { cheap_cost(mesh, ws, lambda_len, lambda_skinny) } else { thresh };
    compute_costs(mesh, ws, lambda_len, lambda_skinny, thresh);

    let (optimal, max_collapses) = (ws.optimal, if ws.max_remove == 0 { usize::MAX } else { ws.max_remove.div_ceil(2) });
    let (edges, costs, off, v2f, faces) = (&ws.edges, &ws.costs, &ws.v2f_off, &ws.v2f, &mesh.faces);
    let around = |v: u32| &v2f[off[v as usize] as usize..off[v as usize + 1] as usize];
    let ring = |[e0, e1]: [u32; 2]| around(e0).iter().chain(around(e1)).flat_map(|&f| faces[f as usize]);
    // Written as in CUDA (`if (cost > thresh) return;`), so NaN costs stay eligible.
    let eligible = |c: f32| !(c > thresh || (optimal && c == f32::INFINITY));
    ws.live.clear();
    // The original lets every edge compete, which only matters to edges with a NaN cost.
    ws.live.par_extend(costs.par_iter().enumerate().with_min_len(4096).filter_map(|(i, &c)| (!optimal || eligible(c)).then_some(i as u32)));

    // Independent sets: an edge whose key is the minimum of its whole one-ring collapses. Pricing the
    // edges costs far more than choosing among them, so choose again among those the collapses so far
    // do not touch: their neighbourhood, and with it their price, is unchanged.
    ws.collapses.clear();
    ws.vert_kept.clear();
    ws.vert_kept.resize(nv, 1);
    for _ in 0..if optimal { MAX_ROUNDS } else { 1 } {
        ws.vert_min.clear();
        ws.vert_min.resize(nv, u64::MAX);
        {
            let vmin = atomic_u64(&mut ws.vert_min);
            ws.live.par_iter().with_min_len(4096).for_each(|&i| {
                let key = pack_key(i as usize, costs[i as usize]);
                for v in edges[i as usize] {
                    vmin[v as usize].fetch_min(key, Relaxed);
                }
            });
        }
        let vmin = &ws.vert_min;
        let first = ws.collapses.len();
        ws.collapses.par_extend(ws.live.par_iter().copied().with_min_len(4096).filter(|&i| {
            let (e, c) = (edges[i as usize], costs[i as usize]);
            let key = pack_key(i as usize, c);
            eligible(c) && e.iter().all(|&v| vmin[v as usize] == key) && ring(e).all(|v| vmin[v as usize] >= key)
        }));
        let chosen = &ws.collapses[first..];
        if chosen.len() * 50 < first || ws.collapses.len() >= max_collapses {
            break;
        }
        // From here `vert_kept` marks, with 2, vertices of faces that a chosen collapse changes.
        let marks = SyncPtr(ws.vert_kept.as_mut_ptr());
        // SAFETY: racing writes all store the same byte through an atomic.
        let mark = |v: u32| unsafe { (*marks.get().add(v as usize).cast::<AtomicU8>()).store(2, Relaxed) };
        chosen.par_iter().with_min_len(1024).for_each(|&i| ring(edges[i as usize]).for_each(mark));
        let marked = &ws.vert_kept;
        ws.next.clear();
        ws.next.par_extend(
            ws.live.par_iter().copied().with_min_len(4096).filter(|&i| edges[i as usize].iter().all(|&v| marked[v as usize] != 2)),
        );
        std::mem::swap(&mut ws.live, &mut ws.next);
        if ws.live.is_empty() {
            break;
        }
    }

    if ws.collapses.len() > max_collapses {
        let costs = &ws.costs;
        ws.collapses.select_nth_unstable_by(max_collapses, |&a, &b| costs[a as usize].total_cmp(&costs[b as usize]).then(a.cmp(&b)));
        ws.collapses.truncate(max_collapses);
    }

    ws.vert_kept.clear();
    ws.vert_kept.resize(nv, 1);
    ws.face_kept.clear();
    ws.face_kept.resize(nf, 1);
    {
        // Collapses own disjoint face neighbourhoods and endpoints, so the writes never alias.
        let verts = SyncPtr(mesh.vertices.as_mut_ptr());
        let faces = SyncPtr(mesh.faces.as_mut_ptr());
        let vkept = SyncPtr(ws.vert_kept.as_mut_ptr());
        let fkept = SyncPtr(ws.face_kept.as_mut_ptr());
        let (edges, boundary, qems) = (&ws.edges, &ws.boundary, &ws.qems);
        ws.collapses.par_iter().with_min_len(256).for_each(|&i| unsafe {
            let [e0, e1] = edges[i as usize];
            let p0 = *verts.get().add(e0 as usize);
            let p1 = *verts.get().add(e1 as usize);
            let v = target_position(optimal, qems, boundary, e0, e1, p0, p1);
            *verts.get().add(e0 as usize) = v;
            *vkept.get().add(e1 as usize) = 0;
            for &f in around(e0) {
                if (*faces.get().add(f as usize)).contains(&e1) {
                    *fkept.get().add(f as usize) = 0;
                }
            }
            for &f in around(e1) {
                let t = &mut *faces.get().add(f as usize);
                if t[0] == e1 {
                    t[0] = e0;
                } else if t[1] == e1 {
                    t[1] = e0;
                } else if t[2] == e1 {
                    t[2] = e0;
                }
            }
        });
    }

    // Order-preserving compaction.
    ws.vert_map.clear();
    ws.vert_map.resize(nv, 0);
    let mut w = 0usize;
    for i in 0..nv {
        ws.vert_map[i] = w as u32;
        if ws.vert_kept[i] != 0 {
            mesh.vertices[w] = mesh.vertices[i];
            w += 1;
        }
    }
    mesh.vertices.truncate(w);
    let mut w = 0usize;
    for i in 0..nf {
        if ws.face_kept[i] != 0 {
            let t = mesh.faces[i];
            mesh.faces[w] = t.map(|v| ws.vert_map[v as usize]);
            w += 1;
        }
    }
    mesh.faces.truncate(w);
}

fn pack_key(edge: usize, cost: f32) -> u64 {
    ((cost.to_bits() as u64) << 32) | edge as u64
}

fn build_vert2face(faces: &[[u32; 3]], nv: usize, ws: &mut Workspace) {
    let off = &mut ws.v2f_off;
    off.clear();
    off.resize(nv + 1, 0);
    {
        let cnt = atomic_u32(&mut off[..nv]);
        faces.par_iter().with_min_len(4096).for_each(|f| {
            for &v in f {
                cnt[v as usize].fetch_add(1, Relaxed);
            }
        });
    }
    let total = exclusive_scan(off);
    ws.v2f_cur.clear();
    ws.v2f_cur.extend_from_slice(&off[..nv]);
    ws.v2f.clear();
    ws.v2f.resize(total, 0);
    let out = SyncPtr(ws.v2f.as_mut_ptr());
    {
        let cur = atomic_u32(&mut ws.v2f_cur);
        faces.par_iter().enumerate().with_min_len(4096).for_each(|(fi, f)| {
            for &v in f {
                let pos = cur[v as usize].fetch_add(1, Relaxed);
                unsafe { *out.get().add(pos as usize) = fi as u32 };
            }
        });
    }
    // Atomic slots arrive in arbitrary order; sort each list for determinism.
    let off = &ws.v2f_off;
    (0..nv).into_par_iter().with_min_len(4096).for_each(|v| {
        let (s, e) = (off[v] as usize, off[v + 1] as usize);
        let seg = unsafe { std::slice::from_raw_parts_mut(out.get().add(s), e - s) };
        seg.sort_unstable();
    });
}

/// Gathers the other vertices of every face around `v`, sorted (each neighbour appears once per
/// face sharing that edge).
fn gather_neighbors(v: u32, faces: &[[u32; 3]], around: &[u32], scratch: &mut Vec<u32>) {
    scratch.clear();
    for &f in around {
        for &u in &faces[f as usize] {
            if u != v {
                scratch.push(u);
            }
        }
    }
    scratch.sort_unstable();
}

fn build_edges(faces: &[[u32; 3]], nv: usize, ws: &mut Workspace) {
    let (off, v2f) = (&ws.v2f_off, &ws.v2f);
    ws.boundary.clear();
    ws.boundary.resize(nv, 0);
    const CHUNK: usize = 1 << 14;
    let parts: Vec<Vec<[u32; 2]>> = ws
        .boundary
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(c, bnd)| {
            let (mut out, mut scratch) = (Vec::with_capacity(bnd.len() * 3 + bnd.len() / 4), Vec::new());
            for (k, bnd) in bnd.iter_mut().enumerate() {
                let v = c * CHUNK + k;
                gather_neighbors(v as u32, faces, &v2f[off[v] as usize..off[v + 1] as usize], &mut scratch);
                for same in scratch.chunk_by(|a, b| a == b) {
                    if same.len() == 1 {
                        *bnd = 1;
                    }
                    if same[0] > v as u32 {
                        out.push([v as u32, same[0]]);
                    }
                }
            }
            out
        })
        .collect();
    ws.edges.clear();
    ws.edges.resize(parts.iter().map(Vec::len).sum(), [0; 2]);
    let mut rest = &mut ws.edges[..];
    let mut slots = Vec::with_capacity(parts.len());
    for p in &parts {
        let (slot, tail) = rest.split_at_mut(p.len());
        slots.push(slot);
        rest = tail;
    }
    slots.into_par_iter().zip(&parts).for_each(|(slot, p)| slot.copy_from_slice(p));
}

fn compute_qems(mesh: &Mesh, ws: &mut Workspace) {
    let (verts, optimal) = (&mesh.vertices, ws.optimal);
    ws.planes.clear();
    ws.planes.par_extend(mesh.faces.par_iter().with_min_len(4096).map(|f| {
        let a = verts[f[0] as usize];
        let n = cross(sub(verts[f[1] as usize], a), sub(verts[f[2] as usize], a));
        let n2 = dot(n, n);
        if optimal && !(n2 > 0.0) {
            return [0.0; 4]; // a degenerate face has no plane; the original gets NaN here
        }
        let n = scale(n, 1.0 / n2.sqrt());
        [n[0], n[1], n[2], -dot(n, a)]
    }));
    let (off, v2f, planes) = (&ws.v2f_off, &ws.v2f, &ws.planes);
    ws.qems.clear();
    ws.qems.par_extend((0..verts.len()).into_par_iter().with_min_len(4096).map(|v| {
        let mut q = Qem::default();
        for &f in &v2f[off[v] as usize..off[v + 1] as usize] {
            q.add_plane(planes[f as usize]);
        }
        q
    }));
}

/// `process_incident_tri`: `None` if moving `keep` to `v_new` flips the face, else the skinny term
/// (`Some(None)` when the face contains `other` and disappears).
#[inline]
fn incident_tri(t: [u32; 3], keep: u32, other: u32, verts: &[[f32; 3]], v_new: [f32; 3]) -> Option<Option<f32>> {
    if t.contains(&other) {
        return Some(None);
    }
    let [a, b, c] = t.map(|i| verts[i as usize]);
    let na = if t[0] == keep { v_new } else { a };
    let nb = if t[1] == keep { v_new } else { b };
    let nc = if t[2] == keep { v_new } else { c };
    let old_normal = cross(sub(b, a), sub(c, a));
    let new_e1 = sub(nb, na);
    let new_e2 = sub(nc, na);
    let new_normal = cross(new_e1, new_e2);
    let new_area = 0.5 * dot(new_normal, new_normal).sqrt();
    if dot(old_normal, new_normal) < 0.0 {
        return None;
    }
    let new_e0 = sub(nc, nb);
    let mut denom = norm2(new_e0) + norm2(new_e1) + norm2(new_e2);
    if denom < 1e-12 {
        denom = 1e-12;
    }
    let shape = 4.0 * 3.0f32.sqrt() * new_area / denom;
    // max then min turns NaN into 0 like the original; clamp would keep the NaN.
    #[allow(clippy::manual_clamp)]
    let shape = shape.max(0.0).min(1.0);
    Some(Some(1.0 - shape))
}

/// The cost below which the cheapest [`CHEAPEST`] of the edges lie, from an even sample.
fn cheap_cost(mesh: &Mesh, ws: &Workspace, lambda_len: f32, lambda_skinny: f32) -> f32 {
    let step = (ws.edges.len() / 100_000).max(1);
    let mut c: Vec<f32> =
        ws.edges.par_iter().step_by(step).map(|&e| edge_cost(mesh, ws, e, lambda_len, lambda_skinny, f32::INFINITY)).collect();
    let k = (c.len() as f64 * CHEAPEST) as usize;
    *c.select_nth_unstable_by(k, f32::total_cmp).1
}

fn compute_costs(mesh: &Mesh, ws: &mut Workspace, lambda_len: f32, lambda_skinny: f32, thresh: f32) {
    let mut costs = std::mem::take(&mut ws.costs);
    costs.clear();
    let w = &*ws;
    costs.par_extend(w.edges.par_iter().with_min_len(2048).map(|&e| edge_cost(mesh, w, e, lambda_len, lambda_skinny, thresh)));
    ws.costs = costs;
}

/// What collapsing the edge costs. Over `thresh` it may be a lower bound: the skinny term, which is
/// never negative, is then left out.
fn edge_cost(mesh: &Mesh, ws: &Workspace, [e0, e1]: [u32; 2], lambda_len: f32, lambda_skinny: f32, thresh: f32) -> f32 {
    let (verts, faces) = (&mesh.vertices, &mesh.faces);
    let (off, v2f, qems, boundary) = (&ws.v2f_off, &ws.v2f, &ws.qems, &ws.boundary);
    let around = |v: u32| &v2f[off[v as usize] as usize..off[v as usize + 1] as usize];
    let p0 = verts[e0 as usize];
    let p1 = verts[e1 as usize];
    let v = target_position(ws.optimal, qems, boundary, e0, e1, p0, p1);
    let mut cost = 0.0f32;
    cost += qems[e0 as usize].plus(&qems[e1 as usize]).evaluate(v);
    let len2 = norm2(sub(p1, p0));
    cost += lambda_len * len2;
    if cost > thresh {
        return cost;
    }
    let mut skinny = 0.0f32;
    let mut num_tri = 0u32;
    let sides = around(e0).iter().map(|&f| (f, e0, e1)).chain(around(e1).iter().map(|&f| (f, e1, e0)));
    for (f, keep, other) in sides {
        match incident_tri(faces[f as usize], keep, other, verts, v) {
            None => return f32::INFINITY,
            Some(Some(s)) => {
                skinny += s;
                num_tri += 1;
            }
            Some(None) => {}
        }
    }
    if num_tri > 0 {
        skinny /= num_tri as f32;
    }
    cost += lambda_skinny * skinny * len2;
    cost
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::norm;
    use std::collections::HashMap;
    use std::time::Instant;

    fn torus(nu: usize, nv: usize, big_r: f32, r: f32) -> Mesh {
        let mut vertices = Vec::with_capacity(nu * nv);
        for i in 0..nu {
            let u = i as f32 / nu as f32 * std::f32::consts::TAU;
            for j in 0..nv {
                let v = j as f32 / nv as f32 * std::f32::consts::TAU;
                let rr = big_r + r * v.cos();
                vertices.push([rr * u.cos(), rr * u.sin(), r * v.sin()]);
            }
        }
        let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
        let mut faces = Vec::with_capacity(2 * nu * nv);
        for i in 0..nu {
            for j in 0..nv {
                let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }
        Mesh::new(vertices, faces)
    }

    fn torus_dist_normal(p: [f32; 3], big_r: f32, r: f32) -> (f32, [f32; 3]) {
        let h = (p[0] * p[0] + p[1] * p[1]).sqrt();
        let c = [p[0] / h * big_r, p[1] / h * big_r, 0.0];
        let d = sub(p, c);
        let l = norm(d);
        ((l - r).abs(), scale(d, 1.0 / l))
    }

    /// Cube grid projected onto the unit sphere.
    fn sphere(n: i32) -> Mesh {
        let mut ids: HashMap<[i32; 3], u32> = HashMap::new();
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        let mut vid = |p: [i32; 3], vertices: &mut Vec<[f32; 3]>| {
            *ids.entry(p).or_insert_with(|| {
                let q = p.map(|x| 2.0 * x as f32 / n as f32 - 1.0);
                vertices.push(scale(q, 1.0 / norm(q)));
                vertices.len() as u32 - 1
            })
        };
        for axis in 0..3 {
            for side in [0, n] {
                for i in 0..n {
                    for j in 0..n {
                        let corner = |di: i32, dj: i32| {
                            let mut p = [0; 3];
                            p[axis] = side;
                            p[(axis + 1) % 3] = i + di;
                            p[(axis + 2) % 3] = j + dj;
                            p
                        };
                        let q = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)].map(|p| vid(p, &mut vertices));
                        for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                            let [a, b, c] = t.map(|i| vertices[i as usize]);
                            let nrm = cross(sub(b, a), sub(c, a));
                            faces.push(if dot(nrm, add(add(a, b), c)) > 0.0 { t } else { [t[0], t[2], t[1]] });
                        }
                    }
                }
            }
        }
        Mesh::new(vertices, faces)
    }

    /// `n x n` quads on `[-1, 1]^2`, z = 0, normals +z.
    fn plane(n: usize) -> Mesh {
        let mut vertices = Vec::new();
        for i in 0..=n {
            for j in 0..=n {
                vertices.push([2.0 * i as f32 / n as f32 - 1.0, 2.0 * j as f32 / n as f32 - 1.0, 0.0]);
            }
        }
        let id = |i: usize, j: usize| (i * (n + 1) + j) as u32;
        let mut faces = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
                if (i + j) % 2 == 0 {
                    faces.push([a, b, c]);
                    faces.push([a, c, d]);
                } else {
                    faces.push([a, b, d]);
                    faces.push([b, c, d]);
                }
            }
        }
        Mesh::new(vertices, faces)
    }

    fn face_normal(m: &Mesh, f: [u32; 3]) -> [f32; 3] {
        let [a, b, c] = f.map(|i| m.vertices[i as usize]);
        cross(sub(b, a), sub(c, a))
    }

    fn area(m: &Mesh) -> f64 {
        m.faces.iter().map(|&f| 0.5 * norm(face_normal(m, f)) as f64).sum()
    }

    /// Asserts finite positions and valid, non-repeating indices; returns
    /// `(degenerate faces, duplicate faces)`.
    fn check_valid(m: &Mesh) -> (usize, usize) {
        assert!(m.vertices.iter().flatten().all(|x| x.is_finite()));
        let mut seen = std::collections::HashSet::new();
        let (mut degenerate, mut duplicate) = (0, 0);
        for &f in &m.faces {
            assert!(f.iter().all(|&v| (v as usize) < m.vertices.len()));
            assert!(f[0] != f[1] && f[1] != f[2] && f[0] != f[2], "repeated index {f:?}");
            if norm(face_normal(m, f)) <= 1e-12 {
                degenerate += 1;
            }
            let mut s = f;
            s.sort();
            if !seen.insert(s) {
                duplicate += 1;
            }
        }
        (degenerate, duplicate)
    }

    fn timed_simplify(m: &mut Mesh, target: usize) {
        let f0 = m.faces.len();
        let t = Instant::now();
        simplify(m, target);
        eprintln!("simplify {f0} -> {} faces (target {target}): {:.3}s", m.faces.len(), t.elapsed().as_secs_f32());
    }

    #[test]
    fn simplify_torus() {
        let (big_r, r) = (0.3, 0.1);
        let orig = torus(1000, 1000, big_r, r);
        let mut m = orig.clone();
        timed_simplify(&mut m, 500_000);
        assert!(m.faces.len() <= 500_000 && m.faces.len() > 400_000);
        let (degenerate, duplicate) = check_valid(&m);
        let (mut max_d, mut flipped) = (0.0f32, 0);
        for &f in &m.faces {
            let [a, b, c] = f.map(|i| m.vertices[i as usize]);
            let centroid = scale(add(add(a, b), c), 1.0 / 3.0);
            let (d, n) = torus_dist_normal(centroid, big_r, r);
            max_d = max_d.max(d);
            for p in [a, b, c] {
                max_d = max_d.max(torus_dist_normal(p, big_r, r).0);
            }
            flipped += (dot(face_normal(&m, f), n) <= 0.0) as usize;
        }
        let (a0, a1) = (area(&orig), area(&m));
        eprintln!(
            "torus: max dist {max_d:.2e}, area {a0:.5} -> {a1:.5}, flipped {flipped}, degenerate {degenerate}, duplicate {duplicate}"
        );
        assert!(flipped + degenerate + duplicate <= m.faces.len() / 10_000);
        assert!(max_d < 1e-3);
        assert!((a1 / a0 - 1.0).abs() < 5e-3);
    }

    #[test]
    fn simplify_sphere_strong() {
        let orig = sphere(200);
        let mut m = orig.clone();
        timed_simplify(&mut m, 20_000);
        assert!(m.faces.len() <= 20_000);
        let (degenerate, duplicate) = check_valid(&m);
        let (mut max_d, mut flipped) = (0.0f32, 0);
        for &f in &m.faces {
            let [a, b, c] = f.map(|i| m.vertices[i as usize]);
            let centroid = scale(add(add(a, b), c), 1.0 / 3.0);
            max_d = max_d.max((1.0 - norm(centroid)).abs());
            flipped += (dot(face_normal(&m, f), centroid) <= 0.0) as usize;
        }
        let (a0, a1) = (area(&orig), area(&m));
        eprintln!(
            "sphere: max dist {max_d:.2e}, area {a0:.5} -> {a1:.5}, flipped {flipped}, degenerate {degenerate}, duplicate {duplicate}"
        );
        assert!(flipped + degenerate + duplicate <= 10);
        assert!(max_d < 2e-2);
        assert!((a1 / a0 - 1.0).abs() < 2e-2);
        let euler = m.vertices.len() as i64 - m.faces.len() as i64 * 3 / 2 + m.faces.len() as i64;
        assert_eq!(euler, 2);
    }

    #[test]
    fn simplify_plane_boundary() {
        let orig = plane(300);
        let mut m = orig.clone();
        timed_simplify(&mut m, 10_000);
        assert!(m.faces.len() <= 10_000);
        let (degenerate, duplicate) = check_valid(&m);
        let flipped = m.faces.iter().filter(|&&f| face_normal(&m, f)[2] < 0.0).count();
        eprintln!("plane: flipped {flipped}, degenerate {degenerate}, duplicate {duplicate}");
        assert!(m.vertices.iter().all(|p| p[2] == 0.0 && p[0].abs() <= 1.0 && p[1].abs() <= 1.0));
        // Boundary edges stay on the square outline.
        let mut count: HashMap<(u32, u32), u32> = HashMap::new();
        for f in &m.faces {
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                *count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        let h = 2.0 / 300.0;
        let mut perimeter = 0.0;
        for (&(a, b), &c) in &count {
            if c == 1 {
                let (pa, pb) = (m.vertices[a as usize], m.vertices[b as usize]);
                perimeter += norm(sub(pa, pb));
                for p in [pa, pb] {
                    let d = (1.0 - p[0].abs()).min(1.0 - p[1].abs());
                    assert!(d < 2.0 * h, "boundary vertex moved inside: {p:?}");
                }
            }
        }
        let a = area(&m);
        eprintln!("plane: perimeter {perimeter:.4} (8), area {a:.4} (4)");
        // Corners may be cut: two boundary vertices on different sides collapse to their midpoint.
        assert!(perimeter < 8.0 && perimeter > 7.9);
        assert!(degenerate <= 20);
        assert!((a - 4.0).abs() < 0.01);
    }

    /// Literal sequential transcription of `simplify.cu` (3F edge sort + run-length count, per-face
    /// min by scanning every edge's faces, sequential collapse, compaction).
    fn reference_step(m: &mut Mesh, lambda_len: f32, lambda_skinny: f32, thresh: f32) {
        let (nv, nf) = (m.vertices.len(), m.faces.len());
        let mut v2f = vec![Vec::new(); nv];
        for (fi, f) in m.faces.iter().enumerate() {
            for &v in f {
                v2f[v as usize].push(fi as u32);
            }
        }
        let mut all: Vec<(u32, u32)> =
            m.faces.iter().flat_map(|f| (0..3).map(move |k| (f[k].min(f[(k + 1) % 3]), f[k].max(f[(k + 1) % 3])))).collect();
        all.sort();
        let mut edges: Vec<(u32, u32)> = Vec::new();
        let mut bnd = vec![false; nv];
        let mut i = 0;
        while i < all.len() {
            let mut j = i;
            while j < all.len() && all[j] == all[i] {
                j += 1;
            }
            if j - i == 1 {
                bnd[all[i].0 as usize] = true;
                bnd[all[i].1 as usize] = true;
            }
            edges.push(all[i]);
            i = j;
        }
        let qems: Vec<Qem> = (0..nv)
            .map(|v| {
                let mut q = Qem::default();
                for &f in &v2f[v] {
                    let [a, b, c] = m.faces[f as usize].map(|i| m.vertices[i as usize]);
                    let n = cross(sub(b, a), sub(c, a));
                    let n = scale(n, 1.0 / dot(n, n).sqrt());
                    q.add_plane([n[0], n[1], n[2], -dot(n, a)]);
                }
                q
            })
            .collect();
        let costs: Vec<f32> = edges
            .iter()
            .map(|&(e0, e1)| {
                let (p0, p1) = (m.vertices[e0 as usize], m.vertices[e1 as usize]);
                let v = collapse_position(p0, p1, bnd[e0 as usize], bnd[e1 as usize]);
                let mut cost = 0.0f32;
                cost += qems[e0 as usize].plus(&qems[e1 as usize]).evaluate(v);
                let len2 = norm2(sub(p1, p0));
                cost += lambda_len * len2;
                let (mut sk, mut n) = (0.0f32, 0u32);
                for (keep, other) in [(e0, e1), (e1, e0)] {
                    for &f in &v2f[keep as usize] {
                        match incident_tri(m.faces[f as usize], keep, other, &m.vertices, v) {
                            None => return f32::INFINITY,
                            Some(Some(s)) => {
                                sk += s;
                                n += 1
                            }
                            Some(None) => {}
                        }
                    }
                }
                if n > 0 {
                    sk /= n as f32;
                }
                cost + lambda_skinny * sk * len2
            })
            .collect();
        let mut fmin = vec![u64::MAX; nf];
        for (i, &(e0, e1)) in edges.iter().enumerate() {
            for v in [e0, e1] {
                for &f in &v2f[v as usize] {
                    fmin[f as usize] = fmin[f as usize].min(pack_key(i, costs[i]));
                }
            }
        }
        let mut vkept = vec![true; nv];
        let mut fkept = vec![true; nf];
        for (i, &(e0, e1)) in edges.iter().enumerate() {
            if costs[i] > thresh {
                continue;
            }
            let key = pack_key(i, costs[i]);
            if !v2f[e0 as usize].iter().chain(&v2f[e1 as usize]).all(|&f| fmin[f as usize] == key) {
                continue;
            }
            let (p0, p1) = (m.vertices[e0 as usize], m.vertices[e1 as usize]);
            m.vertices[e0 as usize] = collapse_position(p0, p1, bnd[e0 as usize], bnd[e1 as usize]);
            vkept[e1 as usize] = false;
            for &f in &v2f[e0 as usize] {
                if m.faces[f as usize].contains(&e1) {
                    fkept[f as usize] = false;
                }
            }
            for &f in &v2f[e1 as usize] {
                let t = &mut m.faces[f as usize];
                if let Some(k) = t.iter().position(|&x| x == e1) {
                    t[k] = e0;
                }
            }
        }
        let mut map = vec![0u32; nv];
        let mut verts = Vec::new();
        for v in 0..nv {
            map[v] = verts.len() as u32;
            if vkept[v] {
                verts.push(m.vertices[v]);
            }
        }
        m.faces = (0..nf).filter(|&f| fkept[f]).map(|f| m.faces[f].map(|v| map[v as usize])).collect();
        m.vertices = verts;
    }

    #[test]
    fn simplify_matches_reference() {
        let mut a = torus(120, 90, 0.3, 0.1);
        a.faces.truncate(a.faces.len() - 500); // open boundary
        let mut b = a.clone();
        let mut ws = Workspace::default();
        let mut thresh = THRESH;
        let mut total = 0;
        for _ in 0..40 {
            let nf = a.faces.len();
            simplify_step(&mut a, &mut ws, LAMBDA_EDGE_LENGTH, LAMBDA_SKINNY, thresh as f32);
            reference_step(&mut b, LAMBDA_EDGE_LENGTH, LAMBDA_SKINNY, thresh as f32);
            total += ws.collapses.len();
            assert_eq!(a.faces, b.faces);
            assert!(a.vertices.iter().zip(&b.vertices).all(|(p, q)| p.map(f32::to_bits) == q.map(f32::to_bits)));
            if ((nf - a.faces.len()) as f64) / (nf as f64) < 1e-2 {
                thresh *= 10.0;
            }
        }
        assert!(total > 5000 && a.faces.len() < 4000, "{total} collapses, {} faces", a.faces.len());
    }

    #[test]
    fn optimal_is_closer_and_stays_manifold() {
        let orig = sphere(120);
        let error = |optimal| {
            let mut m = orig.clone();
            simplify_with(&mut m, 500, optimal);
            let r = crate::clean::report(&m);
            assert!(m.faces.len() <= 500 && (!optimal || (r.watertight && m.faces.len() >= 498)), "{r:?}");
            (crate::clean::signed_volume(&m) / crate::clean::signed_volume(&orig) - 1.0).abs()
        };
        let (mid, opt) = (error(false), error(true));
        assert!(opt < 0.5 * mid, "volume error {opt:.4} against {mid:.4}");
    }

    #[test]
    fn simplify_deterministic() {
        let mut a = sphere(120);
        let mut b = a.clone();
        simplify(&mut a, 15_000);
        simplify(&mut b, 15_000);
        assert_eq!(a.faces, b.faces);
        assert!(a.vertices.iter().zip(&b.vertices).all(|(p, q)| p.map(f32::to_bits) == q.map(f32::to_bits)));
    }

    #[test]
    fn simplify_noop_below_target() {
        let mut m = plane(10);
        let before = m.clone();
        simplify(&mut m, 1000);
        assert_eq!(m.faces, before.faces);
    }

    #[test]
    #[ignore = "benchmark"]
    fn simplify_bench_5m() {
        let mut m = torus(2000, 1250, 0.3, 0.1);
        timed_simplify(&mut m, 1_000_000);
        check_valid(&m);
    }
}
