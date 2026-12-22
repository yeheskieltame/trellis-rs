//! Skin weights: each part of the body follows the bones that are near through the body. A hand next to
//! the hip is far from the leg, although only a finger of air lies between them.

use rayon::prelude::*;

use super::skeleton::Skeleton;
use super::solid::{Solid, FAR, STEP};
use crate::mesh::{norm, sub};

/// Rounds of averaging with the neighbour cells, which softens the bend at the joints.
const SMOOTH: usize = 6;

/// Up to four bones and their share, for every filled cell.
pub struct Weights<'a> {
    solid: &'a Solid,
    bones: usize,
    /// Position of a cell in `share`, `u32::MAX` for air.
    slot: Vec<u32>,
    share: Vec<f32>,
}

impl<'a> Weights<'a> {
    pub fn new(solid: &'a Solid, skeleton: &Skeleton) -> Self {
        let n = skeleton.bones.len();
        let cells: Vec<usize> = (0..solid.len()).filter(|&i| solid.inside[i]).collect();
        let mut slot = vec![u32::MAX; solid.len()];
        cells.iter().enumerate().for_each(|(k, &i)| slot[i] = k as u32);

        let far: Vec<Vec<u32>> = skeleton
            .bones
            .par_iter()
            .map(|b| {
                let steps = (norm(sub(b.tail, b.head)) / (0.5 * solid.cell)).ceil() as usize + 1;
                let seeds: Vec<(usize, u32)> = (0..=steps)
                    .filter_map(|k| {
                        let t = k as f32 / steps as f32;
                        let p = std::array::from_fn(|c| b.head[c] + t * (b.tail[c] - b.head[c]));
                        nearest(solid, p)
                    })
                    .collect();
                let d = solid.distance(&seeds, |i| solid.inside[i]);
                cells.iter().map(|&i| d[i]).collect()
            })
            .collect();

        let mut share = vec![0f32; cells.len() * n];
        share.par_chunks_mut(n).enumerate().for_each(|(k, w)| {
            let best = far.iter().map(|d| d[k]).min().unwrap_or(FAR);
            if best == FAR {
                // A loose piece: it goes with the bone nearest in a straight line.
                let p = solid.center(cells[k]);
                let d = |b: usize| segment_distance(p, skeleton.bones[b].head, skeleton.bones[b].tail);
                w[(0..n).min_by(|&a, &b| d(a).total_cmp(&d(b))).unwrap()] = 1.0;
                return;
            }
            let width = 0.4 * best as f32 + 2.0 * STEP;
            for (w, d) in w.iter_mut().zip(&far) {
                if d[k] != FAR {
                    *w = (1.0 - (d[k] - best) as f32 / width).max(0.0).powi(2);
                }
            }
            normalise(w);
        });
        for _ in 0..SMOOTH {
            let old = share.clone();
            share.par_chunks_mut(n).enumerate().for_each(|(k, w)| {
                solid.near(cells[k], 1, |j, _| {
                    if slot[j] != u32::MAX {
                        let o = &old[slot[j] as usize * n..][..n];
                        w.iter_mut().zip(o).for_each(|(w, o)| *w += o);
                    }
                });
                normalise(w);
            });
        }
        Weights { solid, bones: n, slot, share }
    }

    /// The four strongest bones at a point of the surface.
    pub fn at(&self, p: [f32; 3]) -> ([u8; 4], [f32; 4]) {
        let s = self.solid;
        let g: [f32; 3] = std::array::from_fn(|k| (p[k] - s.origin[k]) / s.cell - 0.5);
        let base = g.map(|x| x.floor().max(0.0));
        let mut sum = vec![0f32; self.bones];
        for corner in 0..8 {
            let c = std::array::from_fn(|k| (base[k] as usize + (corner >> k & 1)).min(s.dims[k] - 1));
            let w: f32 = (0..3).map(|k| if corner >> k & 1 == 1 { g[k] - base[k] } else { 1.0 - g[k] + base[k] }).product();
            let slot = self.slot[s.index(c)];
            if slot != u32::MAX && w > 0.0 {
                let o = &self.share[slot as usize * self.bones..][..self.bones];
                sum.iter_mut().zip(o).for_each(|(x, o)| *x += w * o);
            }
        }
        let mut order: Vec<usize> = (0..self.bones).collect();
        order.sort_by(|&a, &b| sum[b].total_cmp(&sum[a]).then(a.cmp(&b)));
        let mut weights: [f32; 4] = std::array::from_fn(|k| order.get(k).map_or(0.0, |&b| sum[b]));
        if weights[0] <= 0.0 {
            weights[0] = 1.0;
        }
        weights.iter_mut().for_each(|w| *w *= (*w > 0.01) as u8 as f32);
        normalise(&mut weights);
        // Unused slots must point at bone 0.
        (std::array::from_fn(|k| if weights[k] > 0.0 { order[k] as u8 } else { 0 }), weights)
    }
}

fn normalise(w: &mut [f32]) {
    let sum: f32 = w.iter().sum();
    if sum > 0.0 {
        w.iter_mut().for_each(|x| *x /= sum);
    }
}

/// The filled cell nearest to `p`, with the way there as its start cost.
fn nearest(solid: &Solid, p: [f32; 3]) -> Option<(usize, u32)> {
    let i = solid.cell_of(p);
    if solid.inside[i] {
        return Some((i, 0));
    }
    let c = solid.coords(i);
    // Bones run inside the body; one that leaves it does so by little.
    let r = 6;
    let range = |k: usize| c[k].saturating_sub(r)..=(c[k] + r).min(solid.dims[k] - 1);
    let mut best: Option<(usize, u32)> = None;
    for y in range(1) {
        for z in range(2) {
            for x in range(0) {
                let j = solid.index([x, y, z]);
                if solid.inside[j] {
                    let d = (norm(sub(solid.center(j), p)) / solid.cell * STEP) as u32;
                    if best.is_none_or(|b| d < b.1) {
                        best = Some((j, d));
                    }
                }
            }
        }
    }
    best
}

fn segment_distance(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let (ab, ap) = (sub(b, a), sub(p, a));
    let t = (crate::mesh::dot(ap, ab) / crate::mesh::dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
    norm(sub(ap, crate::mesh::scale(ab, t)))
}
