//! The model as filled voxels, with distances measured through the body. A straight line from hand to
//! hip crosses air; the way through the body does not, and that is what bones and weights need.

use rayon::prelude::*;

use crate::mesh::{norm, sub, Mesh};

/// Chamfer lengths of a step to a face, edge or corner neighbour. Divide by `STEP` for cells.
const CHAMFER: [u32; 4] = [0, 3, 4, 5];
pub const STEP: f32 = 3.0;
pub const FAR: u32 = u32::MAX;

pub struct Solid {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub cell: f32,
    pub inside: Vec<bool>,
}

impl Solid {
    /// `res` cells along the longest side, with an empty border.
    pub fn new(mesh: &Mesh, res: usize) -> Self {
        let (lo, hi) = mesh.bounds();
        let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max).max(f32::MIN_POSITIVE);
        let cell = extent / res as f32;
        let dims = std::array::from_fn(|k| ((hi[k] - lo[k]) / cell).ceil() as usize + 5);
        let origin = std::array::from_fn(|k| lo[k] - 2.0 * cell);
        let mut s = Solid { dims, origin, cell, inside: Vec::new() };
        let skin = s.skin(mesh);
        s.inside = s.fill(&skin);
        s
    }

    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        !self.inside.contains(&true)
    }

    pub fn index(&self, c: [usize; 3]) -> usize {
        (c[1] * self.dims[2] + c[2]) * self.dims[0] + c[0]
    }

    /// Cells are stored in layers from the ground up.
    pub fn coords(&self, i: usize) -> [usize; 3] {
        let row = i / self.dims[0];
        [i % self.dims[0], row / self.dims[2], row % self.dims[2]]
    }

    pub fn center(&self, i: usize) -> [f32; 3] {
        let c = self.coords(i);
        std::array::from_fn(|k| self.origin[k] + (c[k] as f32 + 0.5) * self.cell)
    }

    pub fn cell_of(&self, p: [f32; 3]) -> usize {
        self.index(std::array::from_fn(|k| (((p[k] - self.origin[k]) / self.cell).max(0.0) as usize).min(self.dims[k] - 1)))
    }

    /// Cells the surface passes through.
    fn skin(&self, mesh: &Mesh) -> Vec<bool> {
        let hit: Vec<std::sync::atomic::AtomicBool> = (0..self.len()).map(|_| false.into()).collect();
        mesh.faces.par_iter().for_each(|f| {
            let [a, b, c] = f.map(|v| mesh.vertices[v as usize]);
            let (ab, ac) = (sub(b, a), sub(c, a));
            let longest = norm(ab).max(norm(ac)).max(norm(sub(c, b)));
            let n = (longest / (0.45 * self.cell)).ceil().max(1.0) as usize;
            for i in 0..=n {
                for j in 0..=n - i {
                    let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                    let p = std::array::from_fn(|k| a[k] + u * ab[k] + v * ac[k]);
                    hit[self.cell_of(p)].store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
        hit.into_iter().map(|b| b.into_inner()).collect()
    }

    /// Everything the air cannot reach. A hole in the surface lets it in, so cells with surface in all
    /// six directions count as filled too.
    fn fill(&self, skin: &[bool]) -> Vec<bool> {
        let mut air = vec![false; self.len()];
        let mut stack = vec![0];
        air[0] = true;
        while let Some(i) = stack.pop() {
            self.near(i, 1, |j, _| {
                if !air[j] && !skin[j] {
                    air[j] = true;
                    stack.push(j);
                }
            });
        }
        let mut sides = vec![0u8; self.len()];
        let step = [1, self.dims[0] * self.dims[2], self.dims[0]];
        for axis in 0..3 {
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            for u in 0..self.dims[b] {
                for v in 0..self.dims[c] {
                    let mut start = [0; 3];
                    (start[b], start[c]) = (u, v);
                    let (first, n) = (self.index(start), self.dims[axis]);
                    for back in [false, true] {
                        let mut seen = false;
                        for k in 0..n {
                            let i = first + step[axis] * if back { n - 1 - k } else { k };
                            seen |= skin[i];
                            sides[i] += seen as u8;
                        }
                    }
                }
            }
        }
        (0..self.len()).map(|i| !air[i] || sides[i] == 6).collect()
    }

    /// Calls `f(neighbour, chamfer length)` for neighbours that differ in up to `corners` coordinates.
    pub fn near(&self, i: usize, corners: usize, mut f: impl FnMut(usize, u32)) {
        let c = self.coords(i);
        let range = |k: usize| c[k].saturating_sub(1)..=(c[k] + 1).min(self.dims[k] - 1);
        for y in range(1) {
            for z in range(2) {
                for x in range(0) {
                    let d = (x != c[0]) as usize + (y != c[1]) as usize + (z != c[2]) as usize;
                    if d > 0 && d <= corners {
                        f(self.index([x, y, z]), CHAMFER[d]);
                    }
                }
            }
        }
    }

    /// Shortest way from the seeds `(cell, start cost)` through cells where `open` holds.
    pub fn distance(&self, seeds: &[(usize, u32)], open: impl Fn(usize) -> bool) -> Vec<u32> {
        let mut dist = vec![FAR; self.len()];
        // Costs are small integers, so buckets by cost replace a heap.
        let mut buckets: Vec<Vec<usize>> = Vec::new();
        let put = |buckets: &mut Vec<Vec<usize>>, d: u32, i: usize| {
            if buckets.len() <= d as usize {
                buckets.resize(d as usize + 1, Vec::new());
            }
            buckets[d as usize].push(i);
        };
        for &(i, d) in seeds {
            if open(i) && d < dist[i] {
                dist[i] = d;
                put(&mut buckets, d, i);
            }
        }
        let mut d = 0;
        while d < buckets.len() {
            for i in std::mem::take(&mut buckets[d]) {
                if dist[i] != d as u32 {
                    continue;
                }
                self.near(i, 3, |j, len| {
                    let to = d as u32 + len;
                    if to < dist[j] && open(j) {
                        dist[j] = to;
                        put(&mut buckets, to, j);
                    }
                });
            }
            d += 1;
        }
        dist
    }

    /// Connected groups of the given cells, largest first.
    pub fn groups(&self, cells: &[usize]) -> Vec<Vec<usize>> {
        let mut left: rustc_hash::FxHashSet<usize> = cells.iter().copied().collect();
        let mut out = Vec::new();
        for &c in cells {
            if !left.remove(&c) {
                continue;
            }
            let mut group = vec![c];
            let mut at = 0;
            while at < group.len() {
                let i = group[at];
                at += 1;
                self.near(i, 3, |j, _| {
                    if left.remove(&j) {
                        group.push(j);
                    }
                });
            }
            out.push(group);
        }
        out.sort_by_key(|g| std::cmp::Reverse(g.len()));
        out
    }

    pub fn centroid(&self, cells: &[usize]) -> [f32; 3] {
        let mut s = [0f64; 3];
        for &i in cells {
            let p = self.center(i);
            (0..3).for_each(|k| s[k] += p[k] as f64);
        }
        s.map(|x| (x / cells.len().max(1) as f64) as f32)
    }
}
