//! Triangle BVH with exact closest-point queries (spec §3.2).
//!
//! Binned-SAH build (parallel over subtrees), triangles stored in leaf order,
//! nearest-child-first traversal pruned by squared box distance. The tree depth is
//! bounded at build time (object-median splits past `MEDIAN_DEPTH`), so the fixed
//! traversal stack can never overflow and queries never silently miss.

use std::mem::MaybeUninit;

use rayon::prelude::*;

use crate::mesh::Mesh;

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub dist: f32,
    pub face: u32,
    /// Barycentric weights of the closest point on `face`.
    pub uvw: [f32; 3],
}

impl Hit {
    /// Result for an empty mesh.
    pub const MISS: Hit = Hit { dist: f32::INFINITY, face: u32::MAX, uvw: [0.0; 3] };
}

/// `count == 0`: interior node whose children are `start` and `start + 1`.
/// Otherwise a leaf over triangles `start..start + count` (leaf order).
#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
struct Node {
    min: [f32; 3],
    start: u32,
    max: [f32; 3],
    count: u32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    tris: Vec<[[f32; 3]; 3]>,
    ids: Vec<u32>,
}

const BINS: usize = 16;
const MAX_LEAF: usize = 8;
const TRAVERSAL_COST: f32 = 1.0;
const MEDIAN_DEPTH: u32 = 56;
/// Stack bound: depth <= MEDIAN_DEPTH + 32 for fewer than 2^32 triangles.
const STACK: usize = 96;
const PAR_MIN: usize = 16 * 1024;

#[derive(Clone, Copy)]
struct Aabb {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Aabb {
    const EMPTY: Aabb = Aabb { lo: [f32::INFINITY; 3], hi: [f32::NEG_INFINITY; 3] };

    #[inline]
    fn grow_point(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
        }
    }

    #[inline]
    fn grow(&mut self, b: &Aabb) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(b.lo[k]);
            self.hi[k] = self.hi[k].max(b.hi[k]);
        }
    }

    fn merge(mut self, b: Aabb) -> Aabb {
        self.grow(&b);
        self
    }

    #[inline]
    fn half_area(&self) -> f32 {
        let d = [self.hi[0] - self.lo[0], self.hi[1] - self.lo[1], self.hi[2] - self.lo[2]];
        if d[0] < 0.0 {
            return 0.0;
        }
        d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
    }

    #[inline]
    fn centroid(&self) -> [f32; 3] {
        [0.5 * (self.lo[0] + self.hi[0]), 0.5 * (self.lo[1] + self.hi[1]), 0.5 * (self.lo[2] + self.hi[2])]
    }
}

struct Builder<'a> {
    boxes: &'a [Aabb],
}

enum Split {
    Leaf,
    Bin { axis: usize, bin: usize, lo: f32, k: f32 },
    Median { axis: usize },
}

#[derive(Clone)]
struct Bins {
    count: [[u32; BINS]; 3],
    bounds: [[Aabb; BINS]; 3],
}

impl Bins {
    fn new() -> Self {
        Bins { count: [[0; BINS]; 3], bounds: [[Aabb::EMPTY; BINS]; 3] }
    }

    fn merge(mut self, o: Bins) -> Bins {
        for a in 0..3 {
            for b in 0..BINS {
                self.count[a][b] += o.count[a][b];
                self.bounds[a][b].grow(&o.bounds[a][b]);
            }
        }
        self
    }
}

#[inline]
fn bin_of(c: f32, lo: f32, k: f32) -> usize {
    (((c - lo) * k) as usize).min(BINS - 1)
}

impl Builder<'_> {
    /// Node bounds and centroid bounds.
    fn bounds(&self, idx: &[u32]) -> (Aabb, Aabb) {
        let seq = |idx: &[u32]| {
            let (mut nb, mut cb) = (Aabb::EMPTY, Aabb::EMPTY);
            for &i in idx {
                let b = &self.boxes[i as usize];
                nb.grow(b);
                cb.grow_point(b.centroid());
            }
            (nb, cb)
        };
        if idx.len() >= PAR_MIN {
            idx.par_chunks(4096).map(seq).reduce(|| (Aabb::EMPTY, Aabb::EMPTY), |a, b| (a.0.merge(b.0), a.1.merge(b.1)))
        } else {
            seq(idx)
        }
    }

    fn choose(&self, idx: &[u32], nb: &Aabb, cb: &Aabb, depth: u32) -> Split {
        let n = idx.len();
        if n <= 2 {
            return Split::Leaf;
        }
        let ext = [cb.hi[0] - cb.lo[0], cb.hi[1] - cb.lo[1], cb.hi[2] - cb.lo[2]];
        let widest = (0..3).max_by(|&a, &b| ext[a].total_cmp(&ext[b])).unwrap();
        if depth >= MEDIAN_DEPTH {
            return Split::Median { axis: widest };
        }
        if !(ext[widest] > 0.0) {
            return if n <= MAX_LEAF { Split::Leaf } else { Split::Median { axis: widest } };
        }
        let ks: [f32; 3] = std::array::from_fn(|a| if ext[a] > 0.0 { BINS as f32 / ext[a] } else { 0.0 });
        let seq = |idx: &[u32]| {
            let mut bins = Bins::new();
            for &i in idx {
                let b = &self.boxes[i as usize];
                let c = b.centroid();
                for a in 0..3 {
                    if ks[a] > 0.0 {
                        let j = bin_of(c[a], cb.lo[a], ks[a]);
                        bins.count[a][j] += 1;
                        bins.bounds[a][j].grow(b);
                    }
                }
            }
            bins
        };
        let bins = if n >= PAR_MIN { idx.par_chunks(4096).map(seq).reduce(Bins::new, Bins::merge) } else { seq(idx) };

        let mut best = (f32::INFINITY, 0usize, 0usize);
        for a in 0..3 {
            if ks[a] == 0.0 {
                continue;
            }
            let mut right_area = [0f32; BINS];
            let mut right_count = [0u32; BINS];
            let (mut acc, mut cnt) = (Aabb::EMPTY, 0u32);
            for j in (1..BINS).rev() {
                acc.grow(&bins.bounds[a][j]);
                cnt += bins.count[a][j];
                right_area[j] = acc.half_area();
                right_count[j] = cnt;
            }
            let (mut acc, mut cnt) = (Aabb::EMPTY, 0u32);
            for j in 0..BINS - 1 {
                acc.grow(&bins.bounds[a][j]);
                cnt += bins.count[a][j];
                let rc = right_count[j + 1];
                if cnt == 0 || rc == 0 {
                    continue;
                }
                let cost = acc.half_area() * cnt as f32 + right_area[j + 1] * rc as f32;
                if cost < best.0 {
                    best = (cost, a, j);
                }
            }
        }
        if !best.0.is_finite() {
            return if n <= MAX_LEAF { Split::Leaf } else { Split::Median { axis: widest } };
        }
        let area = nb.half_area().max(f32::MIN_POSITIVE);
        let split_cost = TRAVERSAL_COST + best.0 / area;
        if n <= MAX_LEAF && n as f32 <= split_cost {
            return Split::Leaf;
        }
        let (_, axis, bin) = best;
        Split::Bin { axis, bin, lo: cb.lo[axis], k: ks[axis] }
    }

    /// Reorders `idx` for the split, returns the size of the left part.
    fn partition(&self, idx: &mut [u32], split: &Split) -> usize {
        match *split {
            Split::Bin { axis, bin, lo, k } => {
                let left = |i: u32| bin_of(self.boxes[i as usize].centroid()[axis], lo, k) <= bin;
                let (mut i, mut j) = (0, idx.len());
                while i < j {
                    if left(idx[i]) {
                        i += 1;
                    } else {
                        j -= 1;
                        idx.swap(i, j);
                    }
                }
                i
            }
            Split::Median { axis } => {
                let mid = idx.len() / 2;
                idx.select_nth_unstable_by(mid, |&a, &b| {
                    let ca = self.boxes[a as usize].centroid()[axis];
                    let cb = self.boxes[b as usize].centroid()[axis];
                    ca.total_cmp(&cb).then(a.cmp(&b))
                });
                mid
            }
            Split::Leaf => unreachable!(),
        }
    }

    /// Builds the subtree for `idx` into `nodes[slot]`; returns its depth.
    fn build_seq(&self, idx: &mut [u32], base: u32, depth: u32, nodes: &mut Vec<Node>, slot: usize) -> u32 {
        let (nb, cb) = self.bounds(idx);
        let split = self.choose(idx, &nb, &cb, depth);
        if let Split::Leaf = split {
            nodes[slot] = Node { min: nb.lo, start: base, max: nb.hi, count: idx.len() as u32 };
            return depth;
        }
        let mid = self.partition(idx, &split);
        let child = nodes.len();
        nodes[slot] = Node { min: nb.lo, start: child as u32, max: nb.hi, count: 0 };
        nodes.push(Node::default());
        nodes.push(Node::default());
        let (l, r) = idx.split_at_mut(mid);
        let dl = self.build_seq(l, base, depth + 1, nodes, child);
        let dr = self.build_seq(r, base + mid as u32, depth + 1, nodes, child + 1);
        dl.max(dr)
    }

    /// Builds the subtree for `idx` with its root at index 0 of the returned nodes.
    fn build_par(&self, idx: &mut [u32], base: u32, depth: u32) -> (Vec<Node>, u32) {
        if idx.len() < 4 * PAR_MIN {
            let mut nodes = Vec::with_capacity(idx.len());
            nodes.push(Node::default());
            let d = self.build_seq(idx, base, depth, &mut nodes, 0);
            return (nodes, d);
        }
        let (nb, cb) = self.bounds(idx);
        let split = self.choose(idx, &nb, &cb, depth);
        if let Split::Leaf = split {
            let leaf = Node { min: nb.lo, start: base, max: nb.hi, count: idx.len() as u32 };
            return (vec![leaf], depth);
        }
        let mid = self.partition(idx, &split);
        let (l, r) = idx.split_at_mut(mid);
        let ((ln, dl), (rn, dr)) = rayon::join(|| self.build_par(l, base, depth + 1), || self.build_par(r, base + mid as u32, depth + 1));
        // Layout: [root, L0, R0, L1.., R1..]; child links inside L and R are >= 1.
        let ll = ln.len() as u32;
        let fix = |mut n: Node, shift: u32| {
            if n.count == 0 {
                n.start += shift;
            }
            n
        };
        let mut out = Vec::with_capacity(1 + ln.len() + rn.len());
        out.push(Node { min: nb.lo, start: 1, max: nb.hi, count: 0 });
        out.push(fix(ln[0], 2));
        out.push(fix(rn[0], ll + 1));
        out.extend(ln[1..].iter().map(|&n| fix(n, 2)));
        out.extend(rn[1..].iter().map(|&n| fix(n, ll + 1)));
        (out, dl.max(dr))
    }
}

#[inline(always)]
fn box_d2(n: &Node, p: [f32; 3]) -> f32 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let d = (n.min[k] - p[k]).max(p[k] - n.max[k]).max(0.0);
        d2 += d * d;
    }
    d2
}

#[inline(always)]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn madd(a: [f32; 3], d: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t]
}

/// Ericson, Real-Time Collision Detection §5.1.5. Returns the squared distance and
/// the barycentric weights of the closest point.
#[inline(always)]
fn closest_on_triangle(p: [f32; 3], t: &[[f32; 3]; 3]) -> (f32, [f32; 3]) {
    let [a, b, c] = *t;
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    let (q, uvw) = 'region: {
        if d1 <= 0.0 && d2 <= 0.0 {
            break 'region (a, [1.0, 0.0, 0.0]);
        }
        let bp = sub(p, b);
        let d3 = dot(ab, bp);
        let d4 = dot(ac, bp);
        if d3 >= 0.0 && d4 <= d3 {
            break 'region (b, [0.0, 1.0, 0.0]);
        }
        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            break 'region (madd(a, ab, v), [1.0 - v, v, 0.0]);
        }
        let cp = sub(p, c);
        let d5 = dot(ab, cp);
        let d6 = dot(ac, cp);
        if d6 >= 0.0 && d5 <= d6 {
            break 'region (c, [0.0, 0.0, 1.0]);
        }
        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            break 'region (madd(a, ac, w), [1.0 - w, 0.0, w]);
        }
        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            break 'region (madd(b, sub(c, b), w), [0.0, 1.0 - w, w]);
        }
        let denom = 1.0 / (va + vb + vc);
        let v = vb * denom;
        let w = vc * denom;
        (madd(madd(a, ab, v), ac, w), [1.0 - v - w, v, w])
    };
    let d = sub(p, q);
    let d2 = dot(d, d);
    if d2.is_finite() {
        (d2, uvw)
    } else {
        closest_on_degenerate(p, t)
    }
}

/// Moller-Trumbore, two-sided. Returns `t` and the barycentric weights.
#[inline(always)]
fn ray_triangle(o: [f32; 3], d: [f32; 3], t: &[[f32; 3]; 3]) -> Option<(f32, [f32; 3])> {
    let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
    let p = crate::mesh::cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, t[0]);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = crate::mesh::cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some((dot(e2, q) * inv, [1.0 - u - v, u, v]))
}

/// Zero-area triangle: closest point over its three edges.
#[cold]
fn closest_on_degenerate(p: [f32; 3], t: &[[f32; 3]; 3]) -> (f32, [f32; 3]) {
    let mut best = (f32::INFINITY, [1.0, 0.0, 0.0]);
    for e in 0..3 {
        let (i, j) = (e, (e + 1) % 3);
        let d = sub(t[j], t[i]);
        let len2 = dot(d, d);
        let s = if len2 > 0.0 { (dot(sub(p, t[i]), d) / len2).clamp(0.0, 1.0) } else { 0.0 };
        let r = sub(p, madd(t[i], d, s));
        let d2 = dot(r, r);
        if d2 < best.0 {
            let mut uvw = [0.0; 3];
            uvw[i] = 1.0 - s;
            uvw[j] = s;
            best = (d2, uvw);
        }
    }
    best
}

impl Bvh {
    pub fn new(mesh: &Mesh) -> Self {
        let v = &mesh.vertices;
        let boxes: Vec<Aabb> = mesh
            .faces
            .par_iter()
            .map(|f| {
                let mut b = Aabb::EMPTY;
                for &i in f {
                    b.grow_point(v[i as usize]);
                }
                b
            })
            .collect();
        if boxes.is_empty() {
            return Bvh { nodes: Vec::new(), tris: Vec::new(), ids: Vec::new() };
        }
        let mut ids: Vec<u32> = (0..boxes.len() as u32).collect();
        let (nodes, depth) = Builder { boxes: &boxes }.build_par(&mut ids, 0, 0);
        assert!((depth as usize) < STACK, "BVH depth {depth} exceeds traversal stack");
        let tris = ids.par_iter().map(|&f| mesh.faces[f as usize].map(|i| v[i as usize])).collect();
        Bvh { nodes, tris, ids }
    }

    pub fn num_faces(&self) -> usize {
        self.ids.len()
    }

    /// Closest point among triangles with squared distance below `best`.
    /// Returns `(squared distance, leaf-order triangle, uvw)`.
    #[inline]
    fn search(&self, p: [f32; 3], best: f32) -> Option<(f32, u32, [f32; 3])> {
        self.search_from(p, best, u32::MAX)
    }

    /// Distance and leaf-order triangle of the closest point nearer than `max_dist`. `seed`, the triangle
    /// found for a point nearby (or `u32::MAX`), only makes it faster.
    #[inline]
    pub(crate) fn near(&self, p: [f32; 3], max_dist: f32, seed: u32) -> Option<(f32, u32)> {
        self.search_from(p, max_dist * max_dist, seed).map(|(d2, t, _)| (d2.sqrt(), t))
    }

    #[inline]
    fn search_from(&self, p: [f32; 3], mut best: f32, seed: u32) -> Option<(f32, u32, [f32; 3])> {
        let nodes = &self.nodes[..];
        if nodes.is_empty() || !(box_d2(&nodes[0], p) < best) {
            return None;
        }
        let mut found = u32::MAX;
        let mut found_uvw = [0.0; 3];
        if seed != u32::MAX {
            let (d2, uvw) = closest_on_triangle(p, &self.tris[seed as usize]);
            if d2 < best {
                (best, found, found_uvw) = (d2, seed, uvw);
            }
        }
        let mut stack = [MaybeUninit::<(u32, f32)>::uninit(); STACK];
        let mut sp = 0usize;
        let mut node = 0usize;
        loop {
            let n = &nodes[node];
            if n.count > 0 {
                let s = n.start as usize;
                for (t, tri) in self.tris[s..s + n.count as usize].iter().enumerate() {
                    let (d2, uvw) = closest_on_triangle(p, tri);
                    if d2 < best {
                        best = d2;
                        found = (s + t) as u32;
                        found_uvw = uvw;
                    }
                }
            } else {
                let l = n.start as usize;
                let dl = box_d2(&nodes[l], p);
                let dr = box_d2(&nodes[l + 1], p);
                let (near, far, dn, df) = if dl <= dr { (l, l + 1, dl, dr) } else { (l + 1, l, dr, dl) };
                if dn < best {
                    if df < best {
                        stack[sp] = MaybeUninit::new((far as u32, df));
                        sp += 1;
                    }
                    node = near;
                    continue;
                }
            }
            loop {
                if sp == 0 {
                    return (found != u32::MAX).then_some((best, found, found_uvw));
                }
                sp -= 1;
                // SAFETY: entries below `sp` were written above.
                let (n, d) = unsafe { stack[sp].assume_init() };
                if d < best {
                    node = n as usize;
                    break;
                }
            }
        }
    }

    pub fn closest(&self, p: [f32; 3]) -> Hit {
        match self.search(p, f32::INFINITY) {
            Some((d2, t, uvw)) => Hit { dist: d2.sqrt(), face: self.ids[t as usize], uvw },
            None => Hit::MISS,
        }
    }

    /// The closest point if it is nearer than `max_dist`, else `None`. Much faster than
    /// [`Bvh::closest`] for points far from the surface.
    pub fn closest_within(&self, p: [f32; 3], max_dist: f32) -> Option<Hit> {
        self.search(p, max_dist * max_dist).map(|(d2, t, uvw)| Hit { dist: d2.sqrt(), face: self.ids[t as usize], uvw })
    }

    /// Nearest triangle hit by the ray `o + t * d` with `t` in `(t_min, t_max)`, as `(t, hit)`.
    /// Both triangle sides count.
    pub fn ray(&self, o: [f32; 3], d: [f32; 3], t_min: f32, t_max: f32) -> Option<(f32, Hit)> {
        self.trace::<false>(o, d, t_min, t_max).map(|(t, i, uvw)| (t, Hit { dist: t, face: self.ids[i as usize], uvw }))
    }

    /// Whether anything blocks the ray. Stops at the first hit, so it is faster than [`Bvh::ray`].
    pub fn occluded(&self, o: [f32; 3], d: [f32; 3], t_min: f32, t_max: f32) -> bool {
        self.trace::<true>(o, d, t_min, t_max).is_some()
    }

    #[inline]
    fn trace<const ANY: bool>(&self, o: [f32; 3], d: [f32; 3], t_min: f32, mut t_max: f32) -> Option<(f32, u32, [f32; 3])> {
        let nodes = &self.nodes[..];
        if nodes.is_empty() {
            return None;
        }
        let inv = d.map(|x| 1.0 / if x.abs() < 1e-20 { 1e-20f32.copysign(x) } else { x });
        let enter = |n: &Node, t_max: f32| -> f32 {
            let (mut lo, mut hi) = (t_min, t_max);
            for k in 0..3 {
                let (a, b) = ((n.min[k] - o[k]) * inv[k], (n.max[k] - o[k]) * inv[k]);
                lo = lo.max(a.min(b));
                hi = hi.min(a.max(b));
            }
            // A little slack keeps rays along a box face from slipping through.
            if lo <= hi * 1.000001 {
                lo
            } else {
                f32::INFINITY
            }
        };
        let mut found = None;
        let mut stack = [MaybeUninit::<(u32, f32)>::uninit(); STACK];
        let mut sp = 0usize;
        let mut node = 0usize;
        if enter(&nodes[0], t_max).is_infinite() {
            return None;
        }
        loop {
            let n = &nodes[node];
            if n.count > 0 {
                let s = n.start as usize;
                for (i, tri) in self.tris[s..s + n.count as usize].iter().enumerate() {
                    if let Some((t, uvw)) = ray_triangle(o, d, tri) {
                        if t > t_min && t < t_max {
                            t_max = t;
                            found = Some((t, (s + i) as u32, uvw));
                            if ANY {
                                return found;
                            }
                        }
                    }
                }
            } else {
                let l = n.start as usize;
                let (tl, tr) = (enter(&nodes[l], t_max), enter(&nodes[l + 1], t_max));
                let (near, far, tn, tf) = if tl <= tr { (l, l + 1, tl, tr) } else { (l + 1, l, tr, tl) };
                if tn.is_finite() {
                    if tf.is_finite() {
                        stack[sp] = MaybeUninit::new((far as u32, tf));
                        sp += 1;
                    }
                    node = near;
                    continue;
                }
            }
            loop {
                if sp == 0 {
                    return found;
                }
                sp -= 1;
                // SAFETY: entries below `sp` were written above.
                let (n, t) = unsafe { stack[sp].assume_init() };
                if t <= t_max {
                    node = n as usize;
                    break;
                }
            }
        }
    }

    /// Parallel batch query.
    pub fn closest_many(&self, points: &[[f32; 3]]) -> Vec<Hit> {
        points.par_iter().with_min_len(256).map(|&p| self.closest(p)).collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::time::Instant;

    pub(crate) struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
        }
        pub fn f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        pub fn point(&mut self, lo: f32, hi: f32) -> [f32; 3] {
            [0; 3].map(|_| lo + (hi - lo) * self.f32())
        }
    }

    /// Icosphere with `20 * 4^level` faces, outward winding.
    pub(crate) fn icosphere(level: u32, radius: f32) -> Mesh {
        let t = (1.0 + 5f32.sqrt()) / 2.0;
        let mut v: Vec<[f32; 3]> = vec![
            [-1.0, t, 0.0],
            [1.0, t, 0.0],
            [-1.0, -t, 0.0],
            [1.0, -t, 0.0],
            [0.0, -1.0, t],
            [0.0, 1.0, t],
            [0.0, -1.0, -t],
            [0.0, 1.0, -t],
            [t, 0.0, -1.0],
            [t, 0.0, 1.0],
            [-t, 0.0, -1.0],
            [-t, 0.0, 1.0],
        ];
        let mut f: Vec<[u32; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..level {
            let mut mid = std::collections::HashMap::new();
            let mut nf = Vec::with_capacity(f.len() * 4);
            let mut m = |a: u32, b: u32, v: &mut Vec<[f32; 3]>| -> u32 {
                *mid.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let (p, q) = (v[a as usize], v[b as usize]);
                    v.push([(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0, (p[2] + q[2]) / 2.0]);
                    v.len() as u32 - 1
                })
            };
            for &[a, b, c] in &f {
                let (ab, bc, ca) = (m(a, b, &mut v), m(b, c, &mut v), m(c, a, &mut v));
                nf.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
            }
            f = nf;
        }
        for p in &mut v {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            *p = p.map(|x| x / l * radius);
        }
        Mesh::new(v, f)
    }

    fn brute(mesh: &Mesh, p: [f32; 3]) -> f32 {
        mesh.faces.iter().map(|f| closest_on_triangle(p, &f.map(|i| mesh.vertices[i as usize])).0).fold(f32::INFINITY, f32::min).sqrt()
    }

    #[test]
    fn bvh_matches_brute_force() {
        let mut rng = Rng::new(7);
        let mut mesh = icosphere(4, 0.3);
        // Random soup and degenerate triangles (repeated index, collinear, duplicate).
        let n0 = mesh.vertices.len() as u32;
        for _ in 0..300 {
            let c = rng.point(-0.5, 0.5);
            for _ in 0..3 {
                let d = rng.point(-0.05, 0.05);
                mesh.vertices.push([c[0] + d[0], c[1] + d[1], c[2] + d[2]]);
            }
        }
        for i in 0..300 {
            let b = n0 + 3 * i;
            mesh.faces.push([b, b + 1, b + 2]);
        }
        let k = mesh.vertices.len() as u32;
        mesh.vertices.extend([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.4, 0.4, 0.4]]);
        mesh.faces.extend([[k, k + 1, k + 2], [k, k, k + 2], [k + 1, k + 1, k + 1], [0, 1, 2], [0, 1, 2]]);

        let bvh = Bvh::new(&mesh);
        let pts: Vec<[f32; 3]> = (0..4000).map(|_| rng.point(-0.7, 0.7)).collect();
        let hits = bvh.closest_many(&pts);
        for (p, h) in pts.iter().zip(&hits) {
            let want = brute(&mesh, *p);
            assert_eq!(h.dist, want, "at {p:?}");
            let f = mesh.faces[h.face as usize];
            let q: [f32; 3] = std::array::from_fn(|k| (0..3).map(|j| h.uvw[j] * mesh.vertices[f[j] as usize][k]).sum());
            let r = sub(*p, q);
            assert!((dot(r, r).sqrt() - h.dist).abs() < 1e-5, "uvw mismatch at {p:?}");
            assert!(h.uvw.iter().all(|&w| (-1e-5..=1.0 + 1e-5).contains(&w)));
            let within = bvh.closest_within(*p, want * 1.01 + 1e-6).expect("within");
            assert_eq!(within.dist, want);
            assert!(bvh.closest_within(*p, want * 0.99).is_none());
        }
        // Every vertex queries back at zero distance.
        for (i, &v) in mesh.vertices.iter().enumerate().take(n0 as usize) {
            assert!(bvh.closest(v).dist <= 1e-6, "vertex {i}");
        }
    }

    #[test]
    fn bvh_empty_and_single() {
        let empty = Bvh::new(&Mesh::default());
        assert_eq!(empty.closest([0.0; 3]).face, u32::MAX);
        let one = Bvh::new(&Mesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]));
        let h = one.closest([0.25, 0.25, 1.0]);
        assert_eq!((h.face, h.dist), (0, 1.0));
        assert!((h.uvw[1] - 0.25).abs() < 1e-6 && (h.uvw[2] - 0.25).abs() < 1e-6);
    }

    #[test]
    #[ignore]
    fn bvh_bench() {
        let mesh = icosphere(8, 0.4);
        let t0 = Instant::now();
        let bvh = Bvh::new(&mesh);
        let build = t0.elapsed();
        let mut rng = Rng::new(3);
        let far: Vec<[f32; 3]> = (0..1_000_000).map(|_| rng.point(-0.5, 0.5)).collect();
        let near: Vec<[f32; 3]> = (0..1_000_000)
            .map(|_| {
                let p = rng.point(-1.0, 1.0);
                let l = norm3(p).max(1e-6);
                let s = (0.4 + 0.01 * (rng.f32() - 0.5)) / l;
                p.map(|x| x * s)
            })
            .collect();
        let t1 = Instant::now();
        let a = bvh.closest_many(&far);
        let qf = t1.elapsed();
        let t2 = Instant::now();
        let b = bvh.closest_many(&near);
        let qn = t2.elapsed();
        assert!(a.iter().chain(&b).all(|h| h.face != u32::MAX));
        eprintln!(
            "BVH: {} tris, {} nodes, build {:.3}s; 1M uniform queries {:.3}s; 1M near-surface queries {:.3}s",
            mesh.faces.len(),
            bvh.nodes.len(),
            build.as_secs_f32(),
            qf.as_secs_f32(),
            qn.as_secs_f32()
        );
    }

    fn norm3(p: [f32; 3]) -> f32 {
        dot(p, p).sqrt()
    }
}
